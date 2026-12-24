#!/usr/bin/env python3
"""Download the public evaluation subsets used by the benchmark scripts.

Nothing fetched here is ever committed: everything lands in ``data/`` (git-ignored).
The benchmark images contain people and vehicles, which is exactly why they stay out of
the repository and are only read at evaluation time.

Subsets (all selected deterministically with ``--seed``):

* ``openimages-faces``  Open Images V7 validation images that have "Human face" boxes.
  Two groups: every image that also contains a street object ("street"), and a random
  sample of the remaining ones ("general").
* ``openimages-plates`` Open Images V7 validation images with "Vehicle registration plate"
  boxes.
* ``openimages-street`` Open Images V7 *test* images with street objects, and how many of each
  label they hold. Used to choose thresholds and to measure counting.
* ``turkey``            Street photos from Turkey found in Open Images by their title. Their
  ids and boxes are committed in ``benchmarks/turkey_photos.json``.
* ``coco-street``       COCO val2017 street images, the clean photos of the enhancement test.

Sources and licences are documented in docs/DATA.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OI_META = {
    "validation-annotations-bbox.csv": "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv",
    "class-descriptions-boxable.csv": "https://storage.googleapis.com/openimages/v5/class-descriptions-boxable.csv",
    "validation-images-with-rotation.csv": "https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv",
}
OI_TEST_BOXES = "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv"
OI_TEST_LABELS = (
    "https://storage.googleapis.com/openimages/v5/test-annotations-human-imagelabels-boxable.csv"
)
OI_IMAGE_URL = "https://s3.amazonaws.com/open-images-dataset/{split}/{image_id}.jpg"
COCO_ANN_URL = (
    "https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip"
)
COCO_IMAGE_URL = "https://s3.amazonaws.com/images.cocodataset.org/val2017/{file_name}"

STREET_OBJECTS = [
    "Car", "Bus", "Bicycle", "Building", "Traffic light", "Street light", "Traffic sign",
    "Motorcycle", "Truck", "Van", "Taxi",
]  # fmt: skip
PERSON_CLASSES = ["Person", "Man", "Woman", "Boy", "Girl"]
VEHICLE_CLASSES = ["Car", "Bus", "Truck", "Van", "Taxi", "Motorcycle"]
COCO_STREET = ["car", "bus", "truck", "traffic light", "bicycle", "motorcycle", "stop sign"]
COCO_COUNTED = ["person", *COCO_STREET]
ALL_SUBSETS = [
    "openimages-faces", "openimages-plates", "openimages-street", "turkey", "coco-street",
]  # fmt: skip
TURKEY_LIST = Path(__file__).resolve().parents[1] / "benchmarks/turkey_photos.json"

# label of this project -> Open Images classes. A taxi is annotated as "Taxi", as "Car" or as
# both, so "car" here means every car, taxis included.
OI_STREET = {
    "person": PERSON_CLASSES,
    "car": ["Car", "Taxi", "Limousine"],
    "minibus or van": ["Van"],
    "bus": ["Bus"],
    "truck": ["Truck"],
    "ambulance": ["Ambulance"],
    "motorcycle": ["Motorcycle"],
    "bicycle": ["Bicycle"],
    "tram or train": ["Train"],
    "boat": ["Boat"],
    "traffic light": ["Traffic light"],
    "traffic sign": ["Traffic sign", "Stop sign"],
    "street light": ["Street light"],
    "bin": ["Waste container"],
    "cat": ["Cat"],
    "dog": ["Dog"],
}
_NOT_ANCHORS = ("person", "car", "boat", "cat", "dog", "tram or train")
OI_ANCHORS = [k for k in OI_STREET if k not in _NOT_ANCHORS]


def fetch(url: str, target: Path) -> Path:
    """Download ``url`` to ``target`` unless it already exists."""
    if target.is_file() and target.stat().st_size > 0:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(url, timeout=300) as response, open(partial, "wb") as out:
        while chunk := response.read(1 << 20):
            out.write(chunk)
    partial.replace(target)
    return target


def fetch_many(jobs: list[tuple[str, Path]], workers: int = 16) -> int:
    """Download many files in parallel; returns the number of failures."""

    def one(job: tuple[str, Path]) -> bool:
        try:
            try:
                fetch(*job)
            except OSError:  # one retry: a dropped connection is common in a long download
                fetch(*job)
            return True
        except Exception as error:
            print(f"  failed: {job[0]} ({error})")
            return False

    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(one, jobs))
    return results.count(False)


def load_openimages(root: Path):
    for name, url in OI_META.items():
        fetch(url, root / name)
    with open(root / "class-descriptions-boxable.csv", encoding="utf-8") as handle:
        mid_to_name = dict(csv.reader(handle))
    per_image: dict[str, list[dict]] = defaultdict(list)
    with open(root / "validation-annotations-bbox.csv", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            per_image[row["ImageID"]].append(
                {
                    "label": mid_to_name[row["LabelName"]],
                    "box": [float(row[k]) for k in ("XMin", "YMin", "XMax", "YMax")],
                    "group": row["IsGroupOf"] == "1",
                    "depiction": row["IsDepiction"] == "1",
                    "occluded": row["IsOccluded"] == "1",
                    "truncated": row["IsTruncated"] == "1",
                }
            )
    return per_image


def write_subset(root: Path, name: str, images: dict[str, dict]) -> None:
    jobs = [
        (
            OI_IMAGE_URL.format(split=images[i].get("split", "validation"), image_id=i),
            root / "images" / f"{i}.jpg",
        )
        for i in sorted(images)
    ]
    failed = fetch_many(jobs)
    kept = {i: v for i, v in images.items() if (root / "images" / f"{i}.jpg").is_file()}
    (root / f"{name}.json").write_text(json.dumps(kept, indent=1), encoding="utf-8")
    print(f"{name}: {len(kept)} images ready ({failed} failed) -> {root / (name + '.json')}")


def openimages_faces(root: Path, seed: int, n_general: int) -> None:
    per_image = load_openimages(root)

    def real_faces(rows):
        return [r for r in rows if r["label"] == "Human face" and not r["depiction"]]

    with_faces = sorted(i for i, rows in per_image.items() if real_faces(rows))
    street = [i for i in with_faces if any(r["label"] in STREET_OBJECTS for r in per_image[i])]
    rest = [i for i in with_faces if i not in set(street)]
    general = random.Random(seed).sample(rest, min(n_general, len(rest)))
    images = {}
    for group, ids in (("street", street), ("general", general)):
        for i in ids:
            images[i] = {
                "group": group,
                "faces": [
                    {k: r[k] for k in ("box", "group", "occluded", "truncated")}
                    for r in real_faces(per_image[i])
                ],
                "persons": [
                    r["box"]
                    for r in per_image[i]
                    if r["label"] in PERSON_CLASSES and not r["group"]
                ],
            }
    write_subset(root, "faces", images)


def openimages_plates(root: Path, seed: int, n: int) -> None:
    per_image = load_openimages(root)
    with_plates = sorted(
        i
        for i, rows in per_image.items()
        if any(r["label"] == "Vehicle registration plate" and not r["depiction"] for r in rows)
    )
    chosen = random.Random(seed).sample(with_plates, min(n, len(with_plates)))
    images = {}
    for i in chosen:
        rows = per_image[i]
        images[i] = {
            "plates": [
                {k: r[k] for k in ("box", "group", "occluded", "truncated")}
                for r in rows
                if r["label"] == "Vehicle registration plate" and not r["depiction"]
            ],
            "vehicles": [r["box"] for r in rows if r["label"] in VEHICLE_CLASSES],
        }
    write_subset(root, "plates", images)


def overlap(a: list[float], b: list[float]) -> float:
    """Intersection over union of two boxes given as x1, y1, x2, y2."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0.0, w) * max(0.0, h)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0 else 0.0


def openimages_street(root: Path, seed: int, n_per_label: int) -> None:
    """Test images with street objects. Only (image, label) pairs a person checked are kept.

    ``counts`` holds the pairs with a known count: the label was confirmed and every object was
    boxed, or a person confirmed that the label is absent (count 0). ``unclear`` holds the
    labels boxed as a group or seen only in a picture of a picture: no count exists for them.
    """
    fetch(OI_META["class-descriptions-boxable.csv"], root / "class-descriptions-boxable.csv")
    with open(root / "class-descriptions-boxable.csv", encoding="utf-8") as handle:
        names = dict(csv.reader(handle))
    labels_of = defaultdict(list)
    for label, classes in OI_STREET.items():
        for name in classes:
            labels_of[name].append(label)

    boxes: dict[str, dict[str, list[list[float]]]] = defaultdict(lambda: defaultdict(list))
    unclear: dict[str, set[str]] = defaultdict(set)
    taxis: dict[str, list[list[float]]] = defaultdict(list)
    with open(fetch(OI_TEST_BOXES, root / "test-annotations-bbox.csv"), encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            image, name = row["ImageID"], names[row["LabelName"]]
            box = [float(row[k]) for k in ("XMin", "YMin", "XMax", "YMax")]
            for label in labels_of.get(name, ()):
                if row["IsGroupOf"] == "1" or row["IsDepiction"] == "1":
                    unclear[image].add(label)
                elif all(overlap(box, other) < 0.7 for other in boxes[image][label]):
                    boxes[image][label].append(box)
                if name == "Taxi" and row["IsGroupOf"] == "0":
                    taxis[image].append(box)
    absent: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    path = fetch(OI_TEST_LABELS, root / "test-annotations-human-imagelabels-boxable.csv")
    with open(path, encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["Confidence"] == "0":
                for label in labels_of.get(names.get(row["LabelName"], ""), ()):
                    absent[row["ImageID"]][label] += 1

    rng = random.Random(seed)
    chosen: set[str] = set()
    for label in OI_ANCHORS:
        ids = sorted(i for i, found in boxes.items() if found.get(label))
        chosen.update(rng.sample(ids, min(n_per_label, len(ids))))
    for label in ("tram or train", "boat", "cat", "dog"):  # these need company: a street
        ids = sorted(i for i, f in boxes.items() if f.get(label) and (f.get("car") or f.get("bus")))
        chosen.update(rng.sample(ids, min(n_per_label // 2, len(ids))))
    chosen.update(i for i, found in taxis.items() if found)
    with_cars = sorted(i for i, found in boxes.items() if len(found.get("car", ())) >= 2)
    chosen.update(rng.sample(with_cars, min(n_per_label, len(with_cars))))
    images = {}
    for i in sorted(chosen):
        counts = {k: len(v) for k, v in boxes[i].items() if v and k not in unclear[i]}
        # "person" is only known to be absent when man, woman, boy and girl are ruled out too
        zero = {k for k in absent[i] if k not in boxes[i] and k not in unclear[i]}
        zero -= {"person", "car"}
        images[i] = {
            "split": "test",
            "counts": {k: counts.get(k, 0) for k in OI_STREET if k in counts or k in zero},
            "unclear": sorted(unclear[i]),
            "cars": boxes[i].get("car", []),
            "taxis": taxis.get(i, []),
        }
    write_subset(root, "street", images)


def turkey(root: Path) -> None:
    photos = json.loads(TURKEY_LIST.read_text(encoding="utf-8"))["photos"]
    write_subset(root, "turkey", photos)


def coco_street(root: Path, seed: int, n: int) -> None:
    ann_path = root / "instances_val2017.json"
    if not ann_path.is_file():
        archive = fetch(COCO_ANN_URL, root / "annotations_trainval2017.zip")
        with zipfile.ZipFile(archive) as zf, open(ann_path, "wb") as out:
            out.write(zf.read("annotations/instances_val2017.json"))
        archive.unlink()
    data = json.loads(ann_path.read_text(encoding="utf-8"))
    cat_name = {c["id"]: c["name"] for c in data["categories"]}
    counts: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    crowd: dict[int, set[str]] = defaultdict(set)
    for ann in data["annotations"]:
        name = cat_name[ann["category_id"]]
        if name not in COCO_COUNTED:
            continue
        if ann.get("iscrowd"):
            crowd[ann["image_id"]].add(name)
        else:
            counts[ann["image_id"]][name] += 1
    info = {im["id"]: im for im in data["images"]}
    eligible = sorted(i for i, c in counts.items() if any(c.get(k, 0) > 0 for k in COCO_STREET))
    chosen = random.Random(seed).sample(eligible, min(n, len(eligible)))
    subset = {
        info[i]["file_name"]: {
            "counts": {k: counts[i].get(k, 0) for k in COCO_COUNTED},
            "crowd_classes": sorted(crowd[i]),
            "width": info[i]["width"],
            "height": info[i]["height"],
        }
        for i in chosen
    }
    jobs = [(COCO_IMAGE_URL.format(file_name=f), root / "val2017" / f) for f in sorted(subset)]
    failed = fetch_many(jobs)
    subset = {f: v for f, v in subset.items() if (root / "val2017" / f).is_file()}
    (root / "street_subset.json").write_text(json.dumps(subset, indent=1), encoding="utf-8")
    print(
        f"coco-street: {len(subset)} of {len(eligible)} eligible images ready "
        f"({failed} failed) -> {root / 'street_subset.json'}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "subsets",
        nargs="*",
        choices=ALL_SUBSETS,
        help="which subsets to fetch (default: all)",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--n-faces-general", type=int, default=150)
    parser.add_argument("--n-plates", type=int, default=300)
    parser.add_argument("--n-street", type=int, default=140, help="images per label")
    parser.add_argument("--n-coco", type=int, default=1000)
    args = parser.parse_args()
    for subset in args.subsets or ALL_SUBSETS:
        if subset == "openimages-faces":
            openimages_faces(args.data_dir / "openimages", args.seed, args.n_faces_general)
        elif subset == "openimages-plates":
            openimages_plates(args.data_dir / "openimages", args.seed, args.n_plates)
        elif subset == "openimages-street":
            openimages_street(args.data_dir / "openimages", args.seed, args.n_street)
        elif subset == "turkey":
            turkey(args.data_dir / "openimages")
        elif subset == "coco-street":
            coco_street(args.data_dir / "coco", args.seed, args.n_coco)


if __name__ == "__main__":
    main()

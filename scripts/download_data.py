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
* ``coco-street``       COCO val2017 images containing at least one street-relevant class.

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
OI_IMAGE_URL = "https://s3.amazonaws.com/open-images-dataset/validation/{image_id}.jpg"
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
ALL_SUBSETS = ["openimages-faces", "openimages-plates", "coco-street"]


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
    jobs = [(OI_IMAGE_URL.format(image_id=i), root / "images" / f"{i}.jpg") for i in sorted(images)]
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
    parser.add_argument("--n-coco", type=int, default=1000)
    args = parser.parse_args()
    for subset in args.subsets or ALL_SUBSETS:
        if subset == "openimages-faces":
            openimages_faces(args.data_dir / "openimages", args.seed, args.n_faces_general)
        elif subset == "openimages-plates":
            openimages_plates(args.data_dir / "openimages", args.seed, args.n_plates)
        elif subset == "coco-street":
            coco_street(args.data_dir / "coco", args.seed, args.n_coco)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Counting accuracy on COCO val2017 street photos, and the count ranges on the scene card.

For every image and class the predicted count (detections at or above the threshold of the
class) is compared with the number of ground-truth instances. The photos are split in two
halves by file name. Everything that is chosen (one threshold per class, the count ranges)
is chosen on the *dev* half; every headline number comes from the *test* half.

Definitions
-----------
* pair: one (image, class). Pairs where both the true and the predicted count are zero are
  ignored, otherwise an easy class that is simply absent would inflate the score.
* exact: predicted count == true count.  within1: |difference| <= 1.
* MAE: mean absolute count error.  bias: mean signed error (negative = under-counting).
* range hit: share of predicted counts whose range on the card holds the true count.
* (image, class) pairs whose class has a COCO "crowd" region in that image are excluded,
  because the true count is undefined there; their number is reported.

The first run takes about 20 minutes on 4 CPU cores. Detections are cached next to the
photos, so later runs take seconds.

YOLOX was trained on COCO train2017; val2017 is the standard held-out split, but it is
the same photo distribution, so expect lower numbers on your own street photos.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from street_scene.config import CountConfig
from street_scene.count_ranges import COVERAGE, fit_ranges
from street_scene.detectors.yolox import YoloxDetector
from street_scene.models import DETECTOR_MODELS, MODELS, model_path

CLASSES = ["person", "car", "bus", "truck", "bicycle", "motorcycle", "traffic light", "stop sign"]
PERSON_BUCKETS = [(1, 3, "1-3 people"), (4, 9, "4-9 people"), (10, 10**6, "10+ people")]
GRID = [round(float(t), 2) for t in np.arange(0.10, 0.75, 0.05)]
FLOOR = 0.1
RANGES_FILE = Path(__file__).resolve().parents[1] / "src/street_scene/data/count_ranges.json"


def summarise(pairs: list[tuple[int, int]]) -> dict:
    """pairs: (true, predicted) with at least one of them non-zero."""
    if not pairs:
        return {"n": 0}
    truth = np.array([p[0] for p in pairs], dtype=float)
    pred = np.array([p[1] for p in pairs], dtype=float)
    error = pred - truth
    return {
        "n": len(pairs),
        "exact": round(float(np.mean(error == 0)), 4),
        "within1": round(float(np.mean(np.abs(error) <= 1)), 4),
        "mae": round(float(np.mean(np.abs(error))), 4),
        "bias": round(float(np.mean(error)), 4),
    }


def collect(files, subset, detections, thresholds: dict[str, float]) -> dict[str, list]:
    """(true, predicted) pairs per class, for all classes together and per crowd size."""
    pairs: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for name in files:
        entry = subset[name]
        for cls in CLASSES:
            if cls in entry["crowd_classes"]:
                continue
            truth = entry["counts"][cls]
            pred = sum(
                1 for label, score in detections[name] if label == cls and score >= thresholds[cls]
            )
            if truth == 0 and pred == 0:
                continue
            pairs[cls].append((truth, pred))
            pairs["all"].append((truth, pred))
            if cls == "person" and truth > 0:
                for low, high, bucket in PERSON_BUCKETS:
                    if low <= truth <= high:
                        pairs[bucket].append((truth, pred))
    return pairs


def detect_all(kind: str, files: list[str], data_dir: Path, models_dir: Path | None) -> dict:
    """[label, score] of every detection, from the cache when the model file is the same."""
    spec = MODELS[DETECTOR_MODELS[kind]]
    cache = data_dir / f"detections_{Path(spec.filename).stem}.json"
    if cache.is_file():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if saved["sha256"] == spec.sha256 and set(files) <= set(saved["images"]):
            return saved["images"]
    detector = YoloxDetector(model_path(spec.key, models_dir))
    images = {}
    for name in files:
        image = cv2.imread(str(data_dir / "val2017" / name))
        images[name] = [[d.label, round(d.score, 4)] for d in detector.detect(image, FLOOR)]
    cache.write_text(json.dumps({"sha256": spec.sha256, "images": images}), encoding="utf-8")
    return images


def tune(files, subset, detections) -> dict[str, float]:
    """The threshold with the lowest count error, class by class."""

    def error(cls: str, threshold: float) -> float:
        pairs = collect(files, subset, detections, dict.fromkeys(CLASSES, threshold))[cls]
        return summarise(pairs).get("mae", 0.0)

    return {cls: min(GRID, key=lambda t, c=cls: error(c, t)) for cls in CLASSES}


def counts(files, subset, detections, cls: str, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Predicted and true count per photo, photos without the class included."""
    rows = [
        (
            sum(1 for lb, s in detections[f] if lb == cls and s >= threshold),
            subset[f]["counts"][cls],
        )
        for f in files
        if cls not in subset[f]["crowd_classes"]
    ]
    predicted, true = np.array(rows).T
    return predicted, true


def check_ranges(files, subset, detections, learned: dict) -> dict:
    """How often the range on the card holds the true count, for counts above zero."""
    hits: dict[str, list[tuple[bool, int]]] = defaultdict(list)
    without = 0
    for cls, entry in learned.items():
        for n, truth in zip(
            *counts(files, subset, detections, cls, entry["threshold"]), strict=True
        ):
            if n == 0:
                continue  # the card only lists classes that were found
            if n >= len(entry["ranges"]):
                without += 1
                continue
            low, high = entry["ranges"][n]
            row = (bool(low <= truth <= high), high - low)
            hits["all"].append(row)
            hits[cls].append(row)
            if cls == "person":
                for a, b, bucket in PERSON_BUCKETS:
                    if a <= n <= b:
                        hits[f"{bucket} counted"].append(row)
    return {
        key: {
            "n": len(rows),
            "hit": round(float(np.mean([r[0] for r in rows])), 4),
            "mean_width": round(float(np.mean([r[1] for r in rows])), 2),
        }
        for key, rows in hits.items()
    } | {"counts_without_a_range": without}


def make_figure(report: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    old, new = (report["people_all_photos"][v] for v in ("v0.1", "v0.2"))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    buckets = [b[2] for b in PERSON_BUCKETS]
    x = np.arange(len(buckets))
    for offset, rows, label, colour in (
        (-0.2, old, "v0.1 (YOLOX-s)", "#9aa7b4"),
        (0.2, new, "v0.2 (YOLOX-l)", "#1f6f8b"),
    ):
        values = [rows[b]["mae"] for b in buckets]
        bars = axes[0].bar(x + offset, values, 0.38, color=colour, label=label)
        axes[0].bar_label(bars, fmt="%.1f", fontsize=9)
    axes[0].set_xticks(x, [f"{b}\n({new[b]['n']} photos)" for b in buckets])
    axes[0].set_ylabel("people miscounted per photo (MAE)")
    axes[0].set_title("People, by how many are in the photo")
    axes[0].legend(frameon=False, fontsize=9)
    ranges = np.array(report["person_ranges"])
    pred = np.arange(len(ranges))
    axes[1].fill_between(pred, ranges[:, 0], ranges[:, 1], color="#1f6f8b", alpha=0.25, step="mid")
    axes[1].plot(pred, pred, color="#1f6f8b")
    axes[1].set_xlabel("people counted")
    axes[1].set_ylabel("people really there")
    axes[1].set_xticks(range(0, len(ranges), 2))
    axes[1].set_title("Range shown on the card (learned on dev photos)")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/coco"))
    parser.add_argument("--models-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("reports/counting_eval.json"))
    args = parser.parse_args()
    subset_path = args.data_dir / "street_subset.json"
    if not subset_path.is_file():
        raise SystemExit("benchmark data missing: run python scripts/download_data.py first")
    subset = json.loads(subset_path.read_text(encoding="utf-8"))
    files = sorted(subset)
    dev, test = files[0::2], files[1::2]
    config = CountConfig()
    in_use = {cls: config.threshold(cls) for cls in CLASSES}

    def people(detections, threshold: float) -> dict:
        # Both versions count people at the same threshold, so nothing was tuned between them
        # and all photos can be used: crowds are rare, the test half alone has about 30.
        pairs = collect(files, subset, detections, {**in_use, "person": threshold})
        return {b[2]: summarise(pairs[b[2]]) for b in PERSON_BUCKETS}

    def score(detections, thresholds) -> dict:
        pairs = collect(test, subset, detections, thresholds)
        return {
            "overall": summarise(pairs["all"]),
            "by_class": {cls: summarise(pairs[cls]) for cls in CLASSES},
            "person_by_crowd_size": {b[2]: summarise(pairs[b[2]]) for b in PERSON_BUCKETS},
        }

    report: dict = {
        "dataset": "COCO val2017, images with at least one of: car, bus, truck, traffic "
        "light, bicycle, motorcycle, stop sign",
        "images": {"dev": len(dev), "test": len(test)},
        "crowd_pairs_excluded": sum(len(subset[name]["crowd_classes"]) for name in test),
        "thresholds_in_use": in_use,
        "range_target": COVERAGE,
        "detectors": {},
    }
    learned: dict = {"coverage": COVERAGE, "learned_on": f"{len(dev)} dev photos", "detectors": {}}
    for kind in DETECTOR_MODELS:
        detections = detect_all(kind, files, args.data_dir, args.models_dir)
        entry = {
            cls: {
                "threshold": in_use[cls],
                "ranges": fit_ranges(*counts(dev, subset, detections, cls, in_use[cls])),
            }
            for cls in CLASSES
        }
        learned["detectors"][kind] = entry
        report["detectors"][kind] = {
            "model": MODELS[DETECTOR_MODELS[kind]].filename,
            "dev_chosen_thresholds": tune(dev, subset, detections),
            "test": score(detections, in_use),
            "ranges_on_test": check_ranges(test, subset, detections, entry),
        }
        if kind == "accurate":
            report["people_all_photos"] = {"v0.2": people(detections, in_use["person"])}
        else:
            report["people_all_photos"]["v0.1"] = people(detections, 0.25)
            report["baseline_v0_1"] = score(detections, dict.fromkeys(CLASSES, 0.25))
    report["person_ranges"] = learned["detectors"]["accurate"]["person"]["ranges"]
    RANGES_FILE.write_text(json.dumps(learned) + "\n", encoding="utf-8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    make_figure(report, args.out.parent / "figures" / "counting.png")
    print("v0.1 baseline   ", report["baseline_v0_1"]["overall"])
    for kind, rows in report["detectors"].items():
        print(f"{kind:<16}", rows["test"]["overall"], "| ranges", rows["ranges_on_test"]["all"])
        for bucket, row in rows["test"]["person_by_crowd_size"].items():
            print(f"    {bucket}: {row}")
        for key, row in rows["ranges_on_test"].items():
            print(f"    range {key}: {row}")
        if rows["dev_chosen_thresholds"] != in_use:
            print(f"    note: dev would choose {rows['dev_chosen_thresholds']}")
    print(f"wrote {args.out} and {RANGES_FILE}")


if __name__ == "__main__":
    main()

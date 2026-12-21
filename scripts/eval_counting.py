#!/usr/bin/env python3
"""Counting accuracy and confidence-threshold sweep on a COCO val2017 street subset.

For every image and class the predicted count (detections at or above a threshold) is
compared with the number of ground-truth instances. The subset is split in two halves by
file name: the threshold is chosen on the *dev* half (lowest mean absolute error) and the
headline numbers are reported on the *test* half.

Definitions
-----------
* pair: one (image, class). Pairs where both the true and the predicted count are zero are
  ignored, otherwise an easy class that is simply absent would inflate the score.
* exact: predicted count == true count.  within1: |difference| <= 1.
* MAE: mean absolute count error.  bias: mean signed error (negative = under-counting).
* (image, class) pairs whose class has a COCO "crowd" region in that image are excluded,
  because the true count is undefined there; their number is reported.

YOLOX-s was trained on COCO train2017; val2017 is the standard held-out split, but it is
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
from street_scene.detectors.yolox import YoloxDetector
from street_scene.models import model_path

CLASSES = ["person", "car", "bus", "truck", "bicycle", "motorcycle", "traffic light", "stop sign"]
PERSON_BUCKETS = [(1, 3, "1-3 people"), (4, 9, "4-9 people"), (10, 10**6, "10+ people")]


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


def collect(files, subset, detections, threshold: float) -> dict[str, list[tuple[int, int]]]:
    pairs: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for name in files:
        entry = subset[name]
        for cls in CLASSES:
            if cls in entry["crowd_classes"]:
                continue
            truth = entry["counts"][cls]
            pred = sum(
                1 for label, score in detections[name] if label == cls and score >= threshold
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


def make_figure(report: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sweep = report["dev_sweep"]
    thresholds = [float(t) for t in sweep]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(thresholds, [sweep[t]["mae"] for t in sweep], marker="o", color="#2a6f97")
    axes[0].axvline(report["selected_threshold"], color="#c1121f", linestyle="--")
    axes[0].set_xlabel("confidence threshold")
    axes[0].set_ylabel("mean absolute count error (dev half)")
    axes[0].set_title("Threshold sweep")
    test = report["test"]["by_class"]
    names = [c for c in CLASSES if test[c]["n"] > 0]
    axes[1].bar(names, [test[c]["exact"] * 100 for c in names], color="#2a6f97")
    axes[1].set_ylabel("exact count match (%)")
    axes[1].set_title("Test half, per class")
    axes[1].tick_params(axis="x", rotation=35)
    axes[1].set_ylim(0, 100)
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
    detector = YoloxDetector(model_path("objects", args.models_dir))
    files = sorted(subset)
    detections: dict[str, list[tuple[str, float]]] = {}
    for name in files:
        image = cv2.imread(str(args.data_dir / "val2017" / name))
        detections[name] = [(d.label, d.score) for d in detector.detect(image, 0.1)]
    dev, test = files[0::2], files[1::2]

    thresholds = [round(float(t), 2) for t in np.arange(0.10, 0.75, 0.05)]
    dev_sweep = {
        f"{t:.2f}": summarise(collect(dev, subset, detections, t)["all"]) for t in thresholds
    }
    selected = min(thresholds, key=lambda t: dev_sweep[f"{t:.2f}"]["mae"])
    pipeline_default = CountConfig().score
    test_pairs = collect(test, subset, detections, selected)
    excluded = sum(len(subset[name]["crowd_classes"]) for name in test)
    report = {
        "dataset": "COCO val2017, images with at least one of: car, bus, truck, traffic "
        "light, bicycle, motorcycle, stop sign (seeded sample)",
        "detector": "YOLOX-s ONNX, 640x640, class-wise NMS IoU 0.45",
        "images": {"dev": len(dev), "test": len(test)},
        "dev_sweep": dev_sweep,
        "selected_threshold": selected,
        "pipeline_default_threshold": pipeline_default,
        "test": {
            "threshold": selected,
            "overall": summarise(test_pairs["all"]),
            "by_class": {cls: summarise(test_pairs[cls]) for cls in CLASSES},
            "person_by_crowd_size": {b[2]: summarise(test_pairs[b[2]]) for b in PERSON_BUCKETS},
            "crowd_pairs_excluded": excluded,
        },
        "test_at_other_thresholds": {
            f"{t:.2f}": summarise(collect(test, subset, detections, t)["all"])
            for t in (0.15, 0.25, 0.35, 0.45, 0.55, 0.65)
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    make_figure(report, args.out.parent / "figures" / "counting.png")
    print(f"selected threshold {selected} (dev MAE {dev_sweep[f'{selected:.2f}']['mae']})")
    print("test overall:", report["test"]["overall"])
    for bucket, row in report["test"]["person_by_crowd_size"].items():
        print(f"  {bucket}: {row}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

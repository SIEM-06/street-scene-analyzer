#!/usr/bin/env python3
"""Counting accuracy on street photos, the taxi rule, and the count ranges on the card.

Photos: 1,330 street photos of the Open Images V7 *test* split. The detector was trained on
Objects365, so none of them is training data. The photos are split in two halves by id.
Everything that is chosen (one threshold per label, the taxi rule, the count ranges) is
chosen on the *dev* half; every headline number comes from the *test* half.

Definitions
-----------
* pair: one (photo, label) that a person checked. Open Images does not check every label in
  every photo; an unchecked label is skipped, because "not marked" does not mean "not there".
  Labels with a group box ("many cars here") are skipped too: their true count is unknown.
* Pairs where the true and the predicted count are both zero are ignored.
* exact: predicted count == true count.  within1: |difference| <= 1.
* MAE: mean absolute count error.  bias: mean signed error (negative = under-counting).
* range hit: share of predicted counts whose range on the card holds the true count.
* "car" is counted with taxis included, as Open Images does; taxis have their own test.

Detections come from the cache of ``scripts/detect_street.py`` (first run: about 25 minutes
on 4 CPU cores for all three detectors), so later runs take seconds.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from detect_street import detect_all

from street_scene.config import CountConfig
from street_scene.count_ranges import COVERAGE, fit_ranges
from street_scene.labels import TAXI
from street_scene.taxi import MIN_SHARE
from street_scene.types import Box

CLASSES = [
    "person", "car", "minibus or van", "bus", "truck", "ambulance", "motorcycle", "bicycle",
    "tram or train", "boat", "traffic light", "traffic sign", "street light", "bin", "cat", "dog",
]  # fmt: skip
# what the detector of v0.2 could name (COCO classes)
SHARED = ["person", "car", "bus", "truck", "motorcycle", "bicycle", "traffic light"]
PERSON_BUCKETS = [(1, 3, "1-3 people"), (4, 9, "4-9 people"), (10, 10**6, "10+ people")]
GRID = [round(float(t), 2) for t in np.arange(0.20, 0.75, 0.05)]
MIN_DEV_PAIRS = 20  # with fewer photos the default threshold stays
MIN_TAXI_PRECISION = 0.8  # calling a private car a taxi is worse than missing a taxi
SHARES = [round(float(t), 2) for t in np.arange(0.10, 0.65, 0.05)]
RANGES_FILE = Path(__file__).resolve().parents[1] / "src/street_scene/data/count_ranges.json"


def predicted(rows: list, cls: str, threshold: float) -> int:
    names = ("car", TAXI) if cls == "car" else (cls,)
    return sum(1 for label, score, *_ in rows if label in names and score >= threshold)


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
    """(true, predicted) pairs per label, for all labels together and per crowd size."""
    pairs: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for name in files:
        for cls, threshold in thresholds.items():
            if cls not in subset[name]["counts"]:
                continue
            truth = subset[name]["counts"][cls]
            pred = predicted(detections[name], cls, threshold)
            if truth == 0 and pred == 0:
                continue
            pairs[cls].append((truth, pred))
            pairs["all"].append((truth, pred))
            if cls == "person" and truth > 0:
                for low, high, bucket in PERSON_BUCKETS:
                    if low <= truth <= high:
                        pairs[bucket].append((truth, pred))
    return pairs


def tune(files, subset, detections, classes, default: float) -> dict[str, float]:
    """The threshold with the lowest count error, label by label."""
    chosen = {}
    for cls in classes:
        rows = {t: collect(files, subset, detections, {cls: t})[cls] for t in GRID}
        checked = sum(1 for f in files if subset[f]["counts"].get(cls, 0) > 0)
        chosen[cls] = (
            min(GRID, key=lambda t, r=rows: summarise(r[t]).get("mae", 0.0))
            if checked >= MIN_DEV_PAIRS
            else default
        )
    return chosen


def counts(files, subset, detections, cls: str, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Predicted and true count per checked photo, photos without the object included."""
    rows = [
        (predicted(detections[f], cls, threshold), subset[f]["counts"][cls])
        for f in files
        if cls in subset[f]["counts"]
    ]
    pred, true = np.array(rows).T
    return pred, true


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


def score(files, subset, detections, thresholds: dict[str, float]) -> dict:
    pairs = collect(files, subset, detections, thresholds)
    return {
        "overall": summarise(pairs["all"]),
        "by_label": {cls: summarise(pairs[cls]) for cls in thresholds},
        "person_by_crowd_size": {b[2]: summarise(pairs[b[2]]) for b in PERSON_BUCKETS},
    }


def taxi_rows(files, subset, detections, threshold: float) -> list[tuple[bool, float]]:
    """(is really a taxi, yellow share) of every detected car that matches a marked car."""
    rows = []
    for name in files:
        marked = [(Box(*b), True) for b in subset[name]["taxis"]]
        marked += [(Box(*b), False) for b in subset[name]["cars"]]
        for label, score_, box, share in detections[name]:
            if label not in ("car", TAXI) or score_ < threshold:
                continue
            best = max(marked, key=lambda m: m[0].iou(Box(*box)), default=None)
            if best is not None and best[0].iou(Box(*box)) >= 0.5:
                rows.append((best[1], share))
    return rows


def taxi_score(rows: list[tuple[bool, float]], share: float) -> dict:
    truth = np.array([r[0] for r in rows])
    said = np.array([r[1] for r in rows]) >= share
    hit = int((truth & said).sum())
    precision, recall = hit / max(int(said.sum()), 1), hit / max(int(truth.sum()), 1)
    return {
        "taxis": int(truth.sum()),
        "other_cars": int((~truth).sum()),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(2 * precision * recall / max(precision + recall, 1e-9), 4),
    }


def choose_share(rows: list[tuple[bool, float]]) -> float:
    """The most taxis found while four in five cars called a taxi really are one."""
    good = [t for t in SHARES if taxi_score(rows, t)["precision"] >= MIN_TAXI_PRECISION]
    return max(good, key=lambda t: taxi_score(rows, t)["recall"])


def turkey_taxi_rows(turkey, detections, threshold: float) -> list[tuple[bool, float]]:
    return [
        (any(Box(*b).iou(Box(*box)) >= 0.8 for b in photo["taxis"]), share)
        for name, photo in turkey.items()
        for label, score_, box, share in detections[name]
        if label in ("car", TAXI) and score_ >= threshold
    ]


def make_figure(report: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    old = report["baseline_v0_2"]["test"]["by_label"]
    new = report["detectors"]["accurate"]["test"]["by_label"]
    labels = sorted((c for c in new if new[c]["n"] >= 5), key=lambda c: new[c]["mae"])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2), width_ratios=[1.35, 1])
    y = np.arange(len(labels))
    axes[0].barh(y, [new[c]["mae"] for c in labels], 0.62, color="#1f6f8b", label="v0.3 (D-FINE-L)")
    known = [i for i, c in enumerate(labels) if c in old]
    axes[0].plot(
        [old[labels[i]]["mae"] for i in known], known, "D", color="#d9822b", ms=7,
        label="v0.2 (YOLOX-l)",
    )  # fmt: skip
    axes[0].set_yticks(y, [f"{c} ({new[c]['n']})" for c in labels])
    axes[0].set_xlabel("average miscount per photo, lower is better")
    axes[0].set_title("Count error by label (photos in brackets)", loc="left")
    axes[0].legend(frameon=False, loc="lower right")
    ranges = np.array(report["person_ranges"])
    pred = np.arange(len(ranges))
    axes[1].fill_between(pred, ranges[:, 0], ranges[:, 1], color="#1f6f8b", alpha=0.25, step="mid")
    axes[1].plot(pred, pred, color="#1f6f8b")
    axes[1].set_xlabel("people counted")
    axes[1].set_ylabel("people really there")
    axes[1].xaxis.get_major_locator().set_params(integer=True)
    axes[1].set_title("Range shown on the card for people", loc="left")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/openimages"))
    parser.add_argument("--models-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("reports/counting_eval.json"))
    args = parser.parse_args()
    if not (args.data_dir / "street.json").is_file():
        raise SystemExit("benchmark data missing: run python scripts/download_data.py first")
    subset = json.loads((args.data_dir / "street.json").read_text(encoding="utf-8"))
    turkey = json.loads((args.data_dir / "turkey.json").read_text(encoding="utf-8"))
    files = sorted(subset)
    dev, test = files[0::2], files[1::2]
    config = CountConfig()
    in_use = {cls: config.threshold(cls) for cls in CLASSES}

    report: dict = {
        "dataset": "Open Images V7 test split, street photos; only labels checked by a person",
        "images": {"dev": len(dev), "test": len(test), "turkey": len(turkey)},
        "labels_with_group_boxes_skipped": sum(len(subset[f]["unclear"]) for f in test),
        "thresholds_in_use": in_use,
        "range_target": COVERAGE,
        "detectors": {},
    }
    learned: dict = {"coverage": COVERAGE, "learned_on": f"{len(dev)} dev photos", "detectors": {}}
    for kind in ("accurate", "fast"):
        detections = detect_all(kind, [*files, *turkey], args.data_dir, args.models_dir)
        entry = {
            cls: {
                "threshold": in_use[cls],
                "ranges": fit_ranges(*counts(dev, subset, detections, cls, in_use[cls])),
            }
            for cls in CLASSES
        }
        learned["detectors"][kind] = entry
        report["detectors"][kind] = {
            "dev_chosen_thresholds": tune(dev, subset, detections, CLASSES, config.score),
            "test": score(test, subset, detections, in_use),
            "test_shared_labels": score(test, subset, detections, {c: in_use[c] for c in SHARED})[
                "overall"
            ],
            "ranges_on_test": check_ranges(test, subset, detections, entry),
        }
        if kind == "accurate":
            rows = taxi_rows(dev, subset, detections, in_use["car"])
            report["taxi"] = {
                "share_in_use": MIN_SHARE,
                "dev_chosen_share": choose_share(rows),
                "dev": {str(t): taxi_score(rows, t) for t in SHARES},
                "test": taxi_score(taxi_rows(test, subset, detections, in_use["car"]), MIN_SHARE),
                "turkey": taxi_score(
                    turkey_taxi_rows(turkey, detections, in_use["car"]), MIN_SHARE
                ),
            }
            seen = Counter(
                TAXI
                if label in ("car", TAXI) and share >= MIN_SHARE
                else label.replace(TAXI, "car")
                for f in turkey
                for label, score_, _, share in detections[f]
                if score_ >= config.threshold(label)
            )
            report["turkey_objects_found"] = dict(seen.most_common())
    old = detect_all("yolox", files, args.data_dir, args.models_dir)
    # The old detector gets the same treatment: its thresholds are chosen on the dev half too.
    old_thresholds = tune(dev, subset, old, SHARED, config.score)
    report["baseline_v0_2"] = {
        "model": "YOLOX-l (COCO)",
        "thresholds": old_thresholds,
        "test": score(test, subset, old, old_thresholds),
    }
    report["person_ranges"] = learned["detectors"]["accurate"]["person"]["ranges"]
    RANGES_FILE.write_text(json.dumps(learned) + "\n", encoding="utf-8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    make_figure(report, args.out.parent / "figures" / "counting.png")
    print("v0.2, 7 shared labels", report["baseline_v0_2"]["test"]["overall"])
    for kind, rows in report["detectors"].items():
        print(f"{kind}, 7 shared labels ", rows["test_shared_labels"])
        print(f"{kind}, all labels      ", rows["test"]["overall"], rows["ranges_on_test"]["all"])
        changed = {c: t for c, t in rows["dev_chosen_thresholds"].items() if t != in_use[c]}
        if changed:
            print(f"    note: dev would choose {changed}")
    print("taxi", report["taxi"]["test"], report["taxi"]["turkey"])
    print("taxi share: dev would choose", report["taxi"]["dev_chosen_share"])
    print(f"wrote {args.out} and {RANGES_FILE}")


if __name__ == "__main__":
    main()

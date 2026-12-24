#!/usr/bin/env python3
"""Measure anonymisation recall on public boxes (Open Images V7 validation).

The criterion is *coverage*, not detection IoU: a ground-truth face or plate counts as
anonymised when at least ``--min-coverage`` (default 80 %) of its box lies inside the
regions the pipeline would obfuscate. That is the quantity that matters for privacy, and
it lets the fallbacks (head band, vehicle band, strict person boxes) be scored on the
same scale as the detectors. The cost of each configuration is the mean share of the
image that gets redacted.

Images are read from ``data/`` (see scripts/download_data.py); nothing is written except
the JSON report and two figures without any image content.

Caveats, also written into the report:
* Open Images faces are mostly medium and large; small street-level faces are
  under-represented. Results are sliced by face height to make that visible.
* Open Images box annotation is not exhaustive for every image, so "redacted area" is a
  cost proxy, not a false-positive rate.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from street_scene.config import AnonymiseConfig
from street_scene.detectors.dfine import DFineDetector
from street_scene.detectors.yunet import SCHEDULES, YuNetFaceDetector
from street_scene.labels import VEHICLES
from street_scene.metrics import boxes_to_mask, coverage
from street_scene.models import model_path
from street_scene.stages.anonymise import plan_redactions
from street_scene.types import Box, Detection

FACE_BUCKETS = [(0, 24, "<24 px"), (24, 48, "24-48 px"), (48, 96, "48-96 px"), (96, 1e9, ">=96 px")]
PLATE_BUCKETS = [(0, 40, "<40 px"), (40, 80, "40-80 px"), (80, 1e9, ">=80 px")]

_FACES_ONLY = {"head_fallback": False, "ignore_faces_on_traffic_lights": False}

# name -> (pass schedule, face score, AnonymiseConfig overrides)
FACE_CONFIGS = {
    "single pass, score>=0.9": ("single", 0.9, _FACES_ONLY),
    "single pass, score>=0.6": ("single", 0.6, _FACES_ONLY),
    "single pass, score>=0.3": ("single", 0.3, _FACES_ONLY),
    "+ native tiles": ("tiles", 0.3, _FACES_ONLY),
    "+ 2x zoomed tiles": ("tiles+zoom", 0.3, _FACES_ONLY),
    "tiles, skip faces on traffic lights": (
        "tiles",
        0.3,
        {**_FACES_ONLY, "ignore_faces_on_traffic_lights": True},
    ),
    "tiles + head fallback (default)": (
        "tiles",
        0.3,
        {"head_fallback": True, "ignore_faces_on_traffic_lights": True},
    ),
    "strict (zoomed tiles, whole persons)": (
        "tiles+zoom",
        0.3,
        {"head_fallback": True, "strict": True, "ignore_faces_on_traffic_lights": True},
    ),
}
PLATE_CONFIGS = {
    "heuristic only": {"plates": "heuristic"},
    "heuristic, band if none found": {"plates": "heuristic+band"},
    "band (default)": {"plates": "band"},
    "strict (band and heuristic)": {"plates": "band", "strict": True},
}


def bucket_of(value: float, buckets) -> str:
    for low, high, name in buckets:
        if low <= value < high:
            return name
    return buckets[-1][2]


def to_pixels(box: list[float], width: int, height: int) -> Box:
    return Box(box[0] * width, box[1] * height, box[2] * width, box[3] * height)


def rate(hits: int, total: int) -> dict:
    return {"n": total, "recall": round(hits / total, 4) if total else None}


def face_mask(
    image: np.ndarray,
    faces: list[Detection],
    objects: list[Detection],
    score: float,
    overrides: dict,
) -> np.ndarray:
    """Boolean mask of what the anonymise stage would redact for people (plates off)."""
    cfg = AnonymiseConfig(face_score=score, plates="off", **overrides)
    kept = [d for d in faces if d.score >= score]
    plan = plan_redactions(image, kept, objects, cfg)
    return boxes_to_mask([r.box for r in plan], image.shape[1], image.shape[0])


def eval_faces(root: Path, face_det, obj_det, min_cov: float, limit: int | None) -> dict:
    subset = json.loads((root / "faces.json").read_text(encoding="utf-8"))
    ids = sorted(subset)[:limit]
    stats = {
        name: {"hit": defaultdict(int), "n": defaultdict(int), "area": [], "seconds": 0.0}
        for name in FACE_CONFIGS
    }
    sweep_thresholds = [round(t, 2) for t in np.arange(0.1, 0.95, 0.1)]
    sweep = {t: {"hit": 0, "n": 0, "area": []} for t in sweep_thresholds}
    group_faces = 0
    for image_id in ids:
        image = cv2.imread(str(root / "images" / f"{image_id}.jpg"))
        if image is None:
            continue
        h, w = image.shape[:2]
        entry = subset[image_id]
        truth = [(to_pixels(f["box"], w, h), f) for f in entry["faces"] if not f["group"]]
        group_faces += sum(1 for f in entry["faces"] if f["group"])
        start = time.perf_counter()
        objects = obj_det.detect(image, 0.25)
        object_seconds = time.perf_counter() - start
        faces_by_pass: dict[str, list[Detection]] = {}
        seconds_by_pass: dict[str, float] = {}
        for key, passes in SCHEDULES.items():
            start = time.perf_counter()
            faces_by_pass[key] = face_det.detect_with_passes(image, 0.1, passes)
            seconds_by_pass[key] = time.perf_counter() - start

        for name, (pass_key, score, overrides) in FACE_CONFIGS.items():
            mask = face_mask(image, faces_by_pass[pass_key], objects, score, overrides)
            entry_stats = stats[name]
            entry_stats["area"].append(float(mask.mean()))
            uses_objects = overrides.get("head_fallback") or overrides.get("strict")
            entry_stats["seconds"] += seconds_by_pass[pass_key] + (
                object_seconds if uses_objects else 0.0
            )
            for box, _ in truth:
                hit = coverage(box, mask) >= min_cov
                for key in ("all", "group:" + entry["group"], bucket_of(box.height, FACE_BUCKETS)):
                    entry_stats["n"][key] += 1
                    entry_stats["hit"][key] += hit
        for threshold in sweep_thresholds:
            mask = face_mask(image, faces_by_pass["tiles+zoom"], objects, threshold, _FACES_ONLY)
            sweep[threshold]["area"].append(float(mask.mean()))
            for box, _ in truth:
                sweep[threshold]["n"] += 1
                sweep[threshold]["hit"] += coverage(box, mask) >= min_cov

    configs = {}
    for name, entry_stats in stats.items():
        configs[name] = {
            "overall": rate(entry_stats["hit"]["all"], entry_stats["n"]["all"]),
            "by_group": {
                g: rate(entry_stats["hit"]["group:" + g], entry_stats["n"]["group:" + g])
                for g in ("street", "general")
            },
            "by_face_height": {
                b[2]: rate(entry_stats["hit"][b[2]], entry_stats["n"][b[2]]) for b in FACE_BUCKETS
            },
            "mean_redacted_area": round(float(np.mean(entry_stats["area"])), 4),
            "seconds_per_image": round(entry_stats["seconds"] / max(1, len(ids)), 3),
        }
    return {
        "dataset": "Open Images V7 validation, 'Human face' boxes (depictions excluded)",
        "images": len(ids),
        "faces_scored": next(iter(stats.values()))["n"]["all"],
        "group_of_faces_excluded": group_faces,
        "min_coverage": min_cov,
        "configs": configs,
        "score_sweep_tiles_faces_only": {
            str(t): {
                "recall": round(v["hit"] / max(1, v["n"]), 4),
                "mean_redacted_area": round(float(np.mean(v["area"])), 4),
            }
            for t, v in sweep.items()
        },
    }


def eval_plates(root: Path, obj_det, min_cov: float, limit: int | None) -> dict:
    subset = json.loads((root / "plates.json").read_text(encoding="utf-8"))
    ids = sorted(subset)[:limit]
    stats = {
        name: {"hit": defaultdict(int), "n": defaultdict(int), "area": []} for name in PLATE_CONFIGS
    }
    inside_detected = total = 0
    for image_id in ids:
        image = cv2.imread(str(root / "images" / f"{image_id}.jpg"))
        if image is None:
            continue
        h, w = image.shape[:2]
        truth = [to_pixels(p["box"], w, h) for p in subset[image_id]["plates"] if not p["group"]]
        objects = obj_det.detect(image, 0.25)
        vehicles = [d.box for d in objects if d.label in VEHICLES]
        for box in truth:
            total += 1
            inside_detected += any(v.contains_point(*box.center) for v in vehicles)
        for name, overrides in PLATE_CONFIGS.items():
            cfg = AnonymiseConfig(head_fallback=False, **overrides)
            plan = [r for r in plan_redactions(image, [], objects, cfg) if "plate" in r.kind]
            mask = boxes_to_mask([r.box for r in plan], w, h)
            stats[name]["area"].append(float(mask.mean()))
            for box in truth:
                hit = coverage(box, mask) >= min_cov
                for key in ("all", bucket_of(box.width, PLATE_BUCKETS)):
                    stats[name]["n"][key] += 1
                    stats[name]["hit"][key] += hit
    configs = {
        name: {
            "overall": rate(s["hit"]["all"], s["n"]["all"]),
            "by_plate_width": {b[2]: rate(s["hit"][b[2]], s["n"][b[2]]) for b in PLATE_BUCKETS},
            "mean_redacted_area": round(float(np.mean(s["area"])), 4),
        }
        for name, s in stats.items()
    }
    return {
        "dataset": "Open Images V7 validation, 'Vehicle registration plate' boxes",
        "images": len(ids),
        "plates_scored": total,
        "min_coverage": min_cov,
        "plate_centre_inside_a_detected_vehicle": rate(inside_detected, total),
        "configs": configs,
    }


def make_figures(report: dict, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    faces = report["faces"]["configs"]
    names = list(faces)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    recalls = [faces[n]["overall"]["recall"] * 100 for n in names]
    bars = ax.barh(names[::-1], recalls[::-1], color="#2a6f97")
    for bar, value in zip(bars, recalls[::-1], strict=True):
        ax.text(value + 0.5, bar.get_y() + bar.get_height() / 2, f"{value:.1f}%", va="center")
    ax.set_xlim(0, 108)
    ax.set_xlabel(
        f"faces with >= {int(report['faces']['min_coverage'] * 100)}% of the box redacted (%)"
    )
    ax.set_title(f"Face anonymisation recall, {report['faces']['faces_scored']} Open Images faces")
    fig.tight_layout()
    fig.savefig(out_dir / "face_recall.png", dpi=150)
    plt.close(fig)

    plates = report["plates"]["configs"]
    names = list(plates)
    fig, ax = plt.subplots(figsize=(9, 3.4))
    recalls = [plates[n]["overall"]["recall"] * 100 for n in names]
    areas = [plates[n]["mean_redacted_area"] * 100 for n in names]
    bars = ax.barh(names[::-1], recalls[::-1], color="#2a6f97")
    for bar, value, area in zip(bars, recalls[::-1], areas[::-1], strict=True):
        ax.text(
            value + 0.5,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1f}%  (redacts {area:.1f}% of the image)",
            va="center",
        )
    ax.set_xlim(0, 150)
    ax.set_xlabel("plates with >= 80% of the box redacted (%)")
    ax.set_title(f"Plate anonymisation recall, {report['plates']['plates_scored']} plates")
    fig.tight_layout()
    fig.savefig(out_dir / "plate_recall.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/openimages"))
    parser.add_argument("--models-dir", type=Path, default=None)
    parser.add_argument("--min-coverage", type=float, default=0.8)
    parser.add_argument("--limit", type=int, default=None, help="use only the first N images")
    parser.add_argument("--out", type=Path, default=Path("reports/anonymisation_eval.json"))
    args = parser.parse_args()
    if not (args.data_dir / "faces.json").is_file():
        raise SystemExit("benchmark data missing: run python scripts/download_data.py first")
    face_det = YuNetFaceDetector(model_path("face", args.models_dir))
    obj_det = DFineDetector(model_path("objects", args.models_dir))
    report = {
        "caveats": [
            "Open Images faces skew medium/large; small street-level faces are rare here.",
            "Annotation is not exhaustive, so redacted area is a cost proxy only.",
            "Coverage recall says the region was obfuscated, not that identification is "
            "impossible (clothing, gait, context and vehicle appearance remain).",
        ],
        "faces": eval_faces(args.data_dir, face_det, obj_det, args.min_coverage, args.limit),
        "plates": eval_plates(args.data_dir, obj_det, args.min_coverage, args.limit),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    make_figures(report, args.out.parent / "figures")
    for name, cfg in report["faces"]["configs"].items():
        print(
            f"faces  {name:<28} recall {cfg['overall']['recall']:.3f}  "
            f"area {cfg['mean_redacted_area']:.3f}  {cfg['seconds_per_image']:.2f} s"
        )
    for name, cfg in report["plates"]["configs"].items():
        print(
            f"plates {name:<28} recall {cfg['overall']['recall']:.3f}  "
            f"area {cfg['mean_redacted_area']:.3f}"
        )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

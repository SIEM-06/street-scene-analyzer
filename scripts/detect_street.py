#!/usr/bin/env python3
"""Run an object detector over the street benchmark photos and cache what it finds.

The evaluation scripts read the cache, so thresholds and rules can be studied without
running the network again. Usage: python scripts/detect_street.py accurate fast yolox
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from street_scene.models import DETECTOR_MODELS, MODELS, model_path

FLOOR = 0.1


def cache_path(data_dir: Path, kind: str) -> Path:
    return data_dir / f"detections_{kind}.json"


def corners(box) -> tuple[float, float, float, float]:
    return box.x1, box.y1, box.x2, box.y2


def make_detector(kind: str, models_dir: Path | None):
    """(detector, checksum). ``yolox`` is the detector of v0.2, kept as the baseline."""
    if kind == "yolox":
        from yolox_baseline import SPEC, YoloxDetector, fetch_yolox

        return YoloxDetector(fetch_yolox(models_dir)), SPEC["sha256"]
    from street_scene.detectors.dfine import DFineDetector

    key = DETECTOR_MODELS[kind]
    return DFineDetector(model_path(key, models_dir)), MODELS[key].sha256


def detect_all(kind: str, files: list[str], data_dir: Path, models_dir: Path | None = None) -> dict:
    """image id -> [label, score, box in fractions of the photo, yellow share] per object."""
    from street_scene.taxi import yellow_share

    cache = cache_path(data_dir, kind)
    images = json.loads(cache.read_text(encoding="utf-8")) if cache.is_file() else {}
    missing = [f for f in files if f not in images]
    if missing:
        detector, _ = make_detector(kind, models_dir)
        for name in missing:
            image = cv2.imread(str(data_dir / "images" / f"{name}.jpg"))
            h, w = image.shape[:2]
            images[name] = [
                [
                    d.label,
                    round(d.score, 4),
                    [
                        round(v / side, 4)
                        for v, side in zip(
                            (d.box.x1, d.box.y1, d.box.x2, d.box.y2), (w, h, w, h), strict=True
                        )
                    ],
                    round(yellow_share(image, d.box), 3) if d.label in ("car", "taxi") else 0,
                ]
                for d in detector.detect(image, FLOOR)
            ]
        cache.write_text(json.dumps(images), encoding="utf-8")
    return images


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("kinds", nargs="+", choices=["accurate", "fast", "yolox"])
    parser.add_argument("--data-dir", type=Path, default=Path("data/openimages"))
    parser.add_argument("--models-dir", type=Path, default=None)
    args = parser.parse_args()
    files = [
        name
        for subset in ("street", "turkey")
        for name in json.loads((args.data_dir / f"{subset}.json").read_text(encoding="utf-8"))
    ]
    for kind in args.kinds:
        detections = detect_all(kind, files, args.data_dir, args.models_dir)
        print(f"{kind}: {sum(map(len, detections.values()))} objects in {len(detections)} photos")


if __name__ == "__main__":
    main()

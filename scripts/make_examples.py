#!/usr/bin/env python3
"""Run the real pipeline on privacy-safe images and save example outputs and figures.

Two kinds of input, both safe to publish:

* the licensed sample photos in ``samples/`` (no identifiable people or readable plates),
* drawn synthetic scenes, where "faces" and "plates" are random texture patches. These
  are the only "before" images this project ever shows; ground-truth stub detectors are
  used for them because a real detector does not fire on drawings.

Outputs go to ``reports/examples/`` and ``reports/figures/``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from street_scene.config import PipelineConfig
from street_scene.pipeline import Pipeline, list_images, write_outputs
from street_scene.stages.enhance import conditional_enhance
from street_scene.synth import make_street_scene, render_sign
from street_scene.types import Detection


class _GroundTruthFaces:
    def __init__(self, boxes):
        self.boxes = boxes

    def detect(self, image, score_threshold, schedule="tiles"):
        return [Detection(box, "face", 0.9) for box in self.boxes]


class _GroundTruthObjects:
    def __init__(self, scene):
        self.detections = [Detection(b, "person", 0.9) for b in scene.persons] + [
            Detection(b, "car", 0.9) for b in scene.vehicles
        ]

    def detect(self, image, score_threshold):
        return list(self.detections)


def side_by_side(left: np.ndarray, right: np.ndarray, labels: tuple[str, str]) -> np.ndarray:
    height = min(left.shape[0], right.shape[0])

    def fit(image: np.ndarray, label: str) -> np.ndarray:
        scale = height / image.shape[0]
        image = cv2.resize(image, (round(image.shape[1] * scale), height))
        cv2.rectangle(image, (0, 0), (12 + 11 * len(label), 30), (255, 255, 255), -1)
        cv2.putText(
            image, label, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 1, cv2.LINE_AA
        )
        return image

    gap = np.full((height, 8, 3), 255, np.uint8)
    return np.hstack([fit(left, labels[0]), gap, fit(right, labels[1])])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--samples", type=Path, default=Path("samples"))
    parser.add_argument("--out", type=Path, default=Path("reports"))
    args = parser.parse_args()
    examples, figures = args.out / "examples", args.out / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    # 1. real pipeline, real models, licensed sample photos
    pipeline = Pipeline(PipelineConfig())
    summary = {}
    for path in list_images(args.samples):
        ctx = pipeline.run_file(path)
        write_outputs(ctx, examples)
        summary[path.name] = {
            "counts": ctx.card["counts"],
            "redactions": ctx.card["privacy"]["redactions"],
            "redacted_area_fraction": ctx.card["privacy"]["redacted_area_fraction"],
            "signs": [s["text"] for s in ctx.card["signs"]],
            "composition": {k: v for k, v in ctx.card["composition"].items() if k != "method"},
            "enhancement_applied": ctx.card["enhancement"]["applied"],
            "total_ms": ctx.card["timings_ms"]["total"],
        }
        print(path.name, json.dumps(summary[path.name], ensure_ascii=False))
    (examples / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for name in ("sunset_avenue", "highway_signs", "country_road_sign"):
        cv2.imwrite(
            str(figures / f"example_{name}.jpg"),
            cv2.imread(str(examples / f"{name}.annotated.jpg")),
        )

    # 2. synthetic scene: the only before/after pair we publish
    scene = make_street_scene(np.random.default_rng(42), n_people=3, n_cars=2)
    for strict in (False, True):
        cfg = PipelineConfig()
        cfg.anonymise.strict = strict
        cfg.ocr.enabled = False
        faces = _GroundTruthFaces(scene.faces[:2])  # one "face" is deliberately missed
        ctx = Pipeline(cfg, face_detector=faces, object_detector=_GroundTruthObjects(scene)).run(
            scene.image, "synthetic_scene.png"
        )
        tag = "strict" if strict else "default"
        figure = side_by_side(scene.image, ctx.image, ("synthetic input", f"anonymised ({tag})"))
        cv2.imwrite(str(figures / f"synthetic_before_after_{tag}.png"), figure)

    # 3. enhancement on a deliberately damaged sample (the damage is synthetic and known)
    reference = cv2.imread(str(args.samples / "coastal_highway.jpg"))
    transmission = np.linspace(0.35, 0.60, reference.shape[0], dtype=np.float32)[:, None, None]
    veil = np.array([228.0, 230.0, 232.0]) * (1.0 - transmission)
    hazy = np.clip(reference * transmission + veil, 0, 255).astype(np.uint8)
    restored, info = conditional_enhance(hazy, PipelineConfig().enhance)
    applied = ", ".join(info["applied"]) or "nothing applied"
    cv2.imwrite(
        str(figures / "enhance_haze.jpg"),
        side_by_side(hazy, restored, ("synthetic haze added", f"after: {applied}")),
    )

    # 4. three rendered signs, one per difficulty level
    rng = np.random.default_rng(3)
    signs = [
        render_sign(text, rng, level)
        for text, level in (
            ("İSTİKLAL CADDESİ", "clean"),
            ("Çay Bahçesi", "mild"),
            ("ÜSKÜDAR İSKELESİ", "hard"),
        )
    ]
    cv2.imwrite(str(figures / "rendered_signs.jpg"), np.hstack(signs))
    print(f"wrote examples to {examples} and figures to {figures}")


if __name__ == "__main__":
    main()

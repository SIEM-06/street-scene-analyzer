#!/usr/bin/env python3
"""Sanity-check the sky / vegetation heuristic on drawn scenes with exact masks.

This is weak evidence on purpose and is labelled as such everywhere it is quoted: the
scenes are flat-coloured drawings, so the test only shows that the heuristic does what it
was designed to do under ideal conditions. Real photos need a labelled segmentation set;
``notebooks/colab_segformer_composition.ipynb`` compares the heuristic with SegFormer.

The fractions measured on the committed sample photos are listed for reference, without
ground truth.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from street_scene.compose_heuristic import METHOD, composition, sky_mask, vegetation_mask
from street_scene.pipeline import list_images
from street_scene.synth import make_street_scene


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--samples", type=Path, default=Path("samples"))
    parser.add_argument("--out", type=Path, default=Path("reports/composition_eval.json"))
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    sky_err, veg_err, sky_iou, veg_iou = [], [], [], []
    for _ in range(args.n):
        scene = make_street_scene(
            rng, n_people=int(rng.integers(0, 4)), n_cars=int(rng.integers(0, 4))
        )
        result = composition(scene.image, work_width=scene.image.shape[1])
        sky_err.append(abs(result["sky_fraction"] - scene.sky.mean()))
        veg_err.append(abs(result["vegetation_fraction"] - scene.vegetation.mean()))
        sky = sky_mask(scene.image)
        sky_iou.append(iou(sky, scene.sky))
        veg_iou.append(iou(vegetation_mask(scene.image) & ~sky, scene.vegetation))
    report = {
        "method": METHOD,
        "warning": "Synthetic drawn scenes only. Not validated on real photographs.",
        "synthetic": {
            "scenes": args.n,
            "sky_fraction_mae": round(float(np.mean(sky_err)), 4),
            "vegetation_fraction_mae": round(float(np.mean(veg_err)), 4),
            "sky_iou": round(float(np.mean(sky_iou)), 4),
            "vegetation_iou": round(float(np.mean(veg_iou)), 4),
        },
        "sample_photos_no_ground_truth": {
            path.name: {
                k: v for k, v in composition(cv2.imread(str(path))).items() if k != "method"
            }
            for path in list_images(args.samples)
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["synthetic"], indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

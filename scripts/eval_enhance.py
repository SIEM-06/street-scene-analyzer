#!/usr/bin/env python3
"""PSNR / SSIM of conditional enhancement on controlled synthetic degradations.

Each reference image is damaged in a known way, then restored three ways:

* ``none``         the damaged image itself (the floor to beat),
* ``conditional``  the pipeline's enhance stage: an operation runs only if its test fires,
* ``always``       every operation applied unconditionally (what a fixed pipeline does).

PSNR and SSIM are computed against the undamaged reference. The ``clean`` condition
applies no damage at all: a conditional enhancer should leave such an image alone.

Three image sets:

* ``samples``    the five licensed photos committed in ``samples/`` (always available).
* ``coco_dev``   the first N images of the COCO street subset. The diagnostic thresholds
  were adjusted once after looking at the diagnostic distributions on these images.
* ``coco_test``  the next N images, scored only after the thresholds were frozen.

The COCO sets need ``scripts/download_data.py coco-street``.

``expected_decision_rate`` is the share of images where the diagnostic made the intended
call: nothing on clean images, the matching operation on damaged ones.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from street_scene.config import EnhanceConfig
from street_scene.metrics import psnr, ssim
from street_scene.pipeline import list_images
from street_scene.stages.enhance import conditional_enhance


def degrade(image: np.ndarray, kind: str, rng: np.random.Generator) -> np.ndarray:
    data = image.astype(np.float32)
    if kind == "clean":
        return image.copy()
    if kind == "low_light":
        out = (data / 255.0) ** 2.2 * 255.0 * 0.9
    elif kind == "haze":
        h = image.shape[0]
        transmission = np.linspace(0.35, 0.60, h, dtype=np.float32)[:, None, None]
        out = data * transmission + np.array([228.0, 230.0, 232.0]) * (1.0 - transmission)
    elif kind == "noise":
        out = data + rng.normal(0.0, 15.0, data.shape)
    elif kind == "low_contrast":
        mean = data.mean()
        out = (data - mean) * 0.4 + mean
    elif kind == "colour_cast":
        out = data * np.array([0.72, 0.95, 1.12])  # BGR gains: a warm cast
    else:
        raise ValueError(kind)
    return np.clip(out, 0, 255).astype(np.uint8)


SETS = ("samples", "coco_dev", "coco_test")
DEGRADATIONS = ("clean", "low_light", "haze", "noise", "low_contrast", "colour_cast")
# Which operation(s) count as the right call. Uniform contrast loss and haze are the same
# signal to a no-reference diagnostic (both lift the blacks), so either fix is accepted.
EXPECTED_OPERATIONS: dict[str, set[str]] = {
    "clean": set(),
    "low_light": {"gamma"},
    "haze": {"dehaze"},
    "noise": {"denoise"},
    "low_contrast": {"clahe", "dehaze"},
    "colour_cast": {"white_balance"},
}


def finite(value: float, cap: float = 100.0) -> float:
    """PSNR is infinite for identical images; cap it so averages stay meaningful."""
    return float(min(value, cap))


def evaluate(paths: list[Path], seed: int, max_side: int) -> dict:
    rng = np.random.default_rng(seed)
    conditional_cfg = EnhanceConfig()
    always_cfg = EnhanceConfig(force_all=True)
    rows: dict[str, dict] = {}
    for kind in DEGRADATIONS:
        acc = {m: {"psnr": [], "ssim": []} for m in ("none", "conditional", "always")}
        fired: dict[str, int] = {}
        expected_fired = untouched = 0
        for path in paths:
            reference = cv2.imread(str(path))
            scale = max_side / max(reference.shape[:2])
            if scale < 1:
                reference = cv2.resize(reference, None, fx=scale, fy=scale)
            damaged = degrade(reference, kind, rng)
            conditional, info = conditional_enhance(damaged, conditional_cfg)
            always, _ = conditional_enhance(damaged, always_cfg)
            for name, candidate in (
                ("none", damaged),
                ("conditional", conditional),
                ("always", always),
            ):
                acc[name]["psnr"].append(finite(psnr(reference, candidate)))
                acc[name]["ssim"].append(ssim(reference, candidate))
            names = [op.split("(")[0] for op in info["applied"]]
            for op in names:
                fired[op] = fired.get(op, 0) + 1
            untouched += not names
            expected = EXPECTED_OPERATIONS[kind]
            expected_fired += bool(expected & set(names)) if expected else not names
        rows[kind] = {
            **{
                name: {
                    "psnr": round(float(np.mean(v["psnr"])), 2),
                    "ssim": round(float(np.mean(v["ssim"])), 4),
                }
                for name, v in acc.items()
            },
            "operations_fired": dict(sorted(fired.items())),
            "images_left_untouched": untouched,
            "expected_decision_rate": round(expected_fired / len(paths), 3),
        }
    return {"images": len(paths), "by_degradation": rows}


def make_figure(report: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sets = [k for k in SETS if k in report][-1:]  # the held-out photos; the rest is in the JSON
    fig, axes = plt.subplots(1, len(sets), figsize=(8.5 * len(sets), 4.6), squeeze=False)
    colours = {"none": "#9aa0a6", "conditional": "#2a6f97", "always": "#e09f3e"}
    for ax, key in zip(axes[0], sets, strict=True):
        rows = report[key]["by_degradation"]
        x = np.arange(len(DEGRADATIONS))
        for i, method in enumerate(("none", "conditional", "always")):
            ax.bar(
                x + (i - 1) * 0.27,
                [rows[d][method]["ssim"] for d in DEGRADATIONS],
                0.27,
                label={"none": "damaged input"}.get(method, method),
                color=colours[method],
            )
        ax.set_xticks(x, [d.replace("_", "\n") for d in DEGRADATIONS])
        ax.set_ylabel("SSIM vs. undamaged reference")
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{report[key]['images']} photos ({key.replace('_', ' ')})")
        ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--samples", type=Path, default=Path("samples"))
    parser.add_argument("--coco-dir", type=Path, default=Path("data/coco/val2017"))
    parser.add_argument("--n-coco", type=int, default=40)
    parser.add_argument("--max-side", type=int, default=640)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=Path("reports/enhancement_eval.json"))
    args = parser.parse_args()
    report: dict = {
        "note": "PSNR capped at 100 dB when the output is identical to the reference.",
        "thresholds": EnhanceConfig().model_dump(exclude={"enabled", "force_all"}),
        "samples": evaluate(list_images(args.samples), args.seed, args.max_side),
    }
    if args.coco_dir.is_dir():
        coco = list_images(args.coco_dir)
        report["coco_dev"] = evaluate(coco[: args.n_coco], args.seed, args.max_side)
        report["coco_test"] = evaluate(
            coco[args.n_coco : 2 * args.n_coco], args.seed + 1, args.max_side
        )
    else:
        report["coco_skipped"] = "data/coco/val2017 not present (run scripts/download_data.py)"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    make_figure(report, args.out.parent / "figures" / "enhancement.png")
    for key in SETS:
        if key not in report:
            continue
        print(f"[{key}] {report[key]['images']} images")
        for kind, row in report[key]["by_degradation"].items():
            print(
                f"  {kind:<13} none {row['none']['psnr']:>6.2f} dB/{row['none']['ssim']:.3f}  "
                f"conditional {row['conditional']['psnr']:>6.2f}/{row['conditional']['ssim']:.3f}  "
                f"always {row['always']['psnr']:>6.2f}/{row['always']['ssim']:.3f}  "
                f"decision {row['expected_decision_rate']:.2f} {row['operations_fired']}"
            )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

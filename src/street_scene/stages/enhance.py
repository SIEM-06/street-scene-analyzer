"""Stage 1: conditional enhancement."""

from __future__ import annotations

import numpy as np

from street_scene import enhance_ops as ops
from street_scene.config import EnhanceConfig
from street_scene.stages.base import Stage, register_stage
from street_scene.types import SceneContext


def conditional_enhance(image: np.ndarray, cfg: EnhanceConfig) -> tuple[np.ndarray, dict]:
    """Apply only the operations whose diagnostic fires. Returns the image and a report.

    Order matters: noise first (later steps amplify it), then colour cast, haze, exposure
    and finally local contrast. Each test is evaluated on the image as it is at that point,
    so one fix can make a later one unnecessary.
    """
    before = ops.diagnose(image)
    applied: list[str] = []
    out = image

    sigma = before.noise_sigma
    if cfg.force_all or sigma > cfg.noise_sigma:
        out = ops.denoise(out, sigma)
        applied.append(f"denoise(sigma~{sigma:.1f})")

    if cfg.force_all or ops.cast_strength(out) > cfg.cast_strength:
        out = ops.white_balance(out)
        applied.append("white_balance")

    if cfg.force_all or ops.haze_score(out) > cfg.haze_score:
        out = ops.dehaze(out)
        applied.append("dehaze")

    if cfg.force_all or float(ops.luma(out).mean()) < cfg.dark_mean:
        out, gamma = ops.gamma_to_target(out, cfg.target_mean)
        applied.append(f"gamma({gamma:.2f})")

    y = ops.luma(out)
    p5, p95 = np.percentile(y, [5, 95])
    if cfg.force_all or float(p95 - p5) < cfg.low_contrast_spread:
        out = ops.clahe(out)
        applied.append("clahe")

    report = {"diagnostics": before.as_dict(), "applied": applied}
    return out, report


@register_stage
class EnhanceStage(Stage):
    name = "enhance"

    def run(self, ctx: SceneContext) -> None:
        ctx.image, ctx.enhancement = conditional_enhance(ctx.image, self.config.enhance)

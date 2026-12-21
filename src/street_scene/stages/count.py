"""Stage 3: object counts per class."""

from __future__ import annotations

from collections import Counter

from street_scene.stages.base import Stage, register_stage
from street_scene.types import Detection, SceneContext


def count_objects(detections: list[Detection], score: float, classes: list[str]) -> dict[str, int]:
    """Count detections at or above ``score``, restricted to ``classes``."""
    wanted = set(classes)
    counter = Counter(d.label for d in detections if d.score >= score and d.label in wanted)
    return {label: counter[label] for label in classes if counter[label] > 0}


@register_stage
class CountStage(Stage):
    name = "count"

    def run(self, ctx: SceneContext) -> None:
        cfg = self.config.count
        if ctx.detections is None:
            # anonymise did not run a detector (or is disabled): detect on the current image
            ctx.detections = self.resources.object_detector.detect(ctx.image, cfg.score)
        ctx.detections = [
            d for d in ctx.detections if d.score >= cfg.score and d.label in set(cfg.classes)
        ]
        ctx.counts = count_objects(ctx.detections, cfg.score, cfg.classes)

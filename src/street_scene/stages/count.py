"""Stage 3: object counts per class, each with the range the true number probably lies in."""

from __future__ import annotations

from collections import Counter

from street_scene.config import CountConfig
from street_scene.count_ranges import count_range
from street_scene.stages.base import Stage, register_stage
from street_scene.types import Detection, SceneContext


def countable(detections: list[Detection], cfg: CountConfig) -> list[Detection]:
    """Detections of the configured classes that reach the threshold of their class."""
    wanted = set(cfg.classes)
    return [d for d in detections if d.label in wanted and d.score >= cfg.threshold(d.label)]


@register_stage
class CountStage(Stage):
    name = "count"

    def run(self, ctx: SceneContext) -> None:
        cfg = self.config.count
        if ctx.detections is None:
            # anonymise did not run a detector (or is disabled): detect on the current image
            ctx.detections = self.resources.object_detector.detect(ctx.image, cfg.lowest_threshold)
        ctx.detections = countable(ctx.detections, cfg)
        found = Counter(d.label for d in ctx.detections)
        ctx.counts = {label: found[label] for label in cfg.classes if found[label]}
        detector = self.config.models.detector
        for label, count in ctx.counts.items():
            likely = count_range(detector, label, cfg.threshold(label), count)
            if likely is not None:
                ctx.count_ranges[label] = list(likely)

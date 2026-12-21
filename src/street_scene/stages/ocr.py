"""Stage 5: sign text. Always runs on the anonymised image."""

from __future__ import annotations

from street_scene.ocr_engine import OcrUnavailableError
from street_scene.stages.anonymise import VEHICLE_LABELS
from street_scene.stages.base import Stage, register_stage
from street_scene.textnorm import default_corrector
from street_scene.types import SceneContext, TextLine


@register_stage
class OcrStage(Stage):
    name = "ocr"

    def run(self, ctx: SceneContext) -> None:
        cfg = self.config.ocr
        try:
            lines = self.resources.ocr_engine.read(ctx.image)
        except OcrUnavailableError as error:
            ctx.warnings.append(f"ocr skipped: {error}")
            return
        if cfg.skip_vehicle_regions and ctx.detections:
            vehicles = [d.box for d in ctx.detections if d.label in VEHICLE_LABELS]
            lines = [
                line
                for line in lines
                if not any(v.contains_point(*line.box.center) for v in vehicles)
            ]
        if cfg.post_correct != "off":
            corrector = default_corrector(fuzzy=cfg.post_correct == "skeleton+fuzzy")
            corrected = []
            for line in lines:
                fixed = corrector.correct(line.text)
                corrected.append(
                    TextLine(
                        fixed, line.box, line.confidence, line.text if fixed != line.text else None
                    )
                )
            lines = corrected
        ctx.text_lines = lines

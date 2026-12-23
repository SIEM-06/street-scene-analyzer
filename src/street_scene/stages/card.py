"""Stage 6: assemble the JSON scene card and the annotated image."""

from __future__ import annotations

from collections import Counter

import cv2
import numpy as np

from street_scene import __version__
from street_scene.stages.anonymise import redacted_fraction
from street_scene.stages.base import Stage, register_stage
from street_scene.types import SceneContext

PRIVACY_NOTE = "Blurring is best-effort and not a legal anonymisation guarantee."
_PALETTE = {
    "person": (60, 60, 230),
    "car": (230, 140, 30),
    "bus": (30, 170, 230),
    "truck": (160, 90, 200),
    "bicycle": (60, 180, 75),
    "motorcycle": (200, 60, 160),
    "traffic light": (0, 200, 220),
}
_DEFAULT_COLOUR = (120, 120, 120)


def build_card(ctx: SceneContext, strict: bool, method: str) -> dict:
    """Plain-dict scene card. Contains boxes and counts, never pixels or crops."""
    width, height = ctx.size
    kinds = Counter(r.kind for r in ctx.redactions)
    return {
        "schema_version": "1.1",
        "tool": f"street-scene-analyzer {__version__}",
        "source": ctx.source_name,
        "image": {"width": width, "height": height},
        "privacy": {
            "anonymised": ctx.anonymised,
            "mode": "strict" if strict else "default",
            "method": method,
            "redactions": dict(sorted(kinds.items())),
            "redacted_area_fraction": round(redacted_fraction(ctx.redactions, width, height), 4),
            "note": PRIVACY_NOTE,
        },
        "enhancement": ctx.enhancement,
        "counts": ctx.counts,
        "count_ranges": ctx.count_ranges,
        "objects": [
            {"label": d.label, "score": round(d.score, 3), "box": d.box.as_list()}
            for d in (ctx.detections or [])
        ],
        "composition": ctx.composition,
        "signs": [
            {
                "text": line.text,
                "confidence": round(line.confidence, 1),
                "box": line.box.as_list(),
                **({"raw_text": line.raw_text} if line.raw_text else {}),
            }
            for line in ctx.text_lines
        ],
        "timings_ms": {**ctx.timings_ms, "total": round(sum(ctx.timings_ms.values()), 2)},
        "warnings": ctx.warnings,
    }


def annotate(ctx: SceneContext) -> np.ndarray:
    """Draw detection and sign boxes on a copy of the (anonymised) image."""
    out = ctx.image.copy()
    h, w = out.shape[:2]
    thickness = max(1, round(min(h, w) / 400))
    scale = max(0.4, min(h, w) / 1100)
    for det in ctx.detections or []:
        colour = _PALETTE.get(det.label, _DEFAULT_COLOUR)
        x1, y1, x2, y2 = det.box.as_list()
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, thickness)
        label = f"{det.label} {det.score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        top = max(0, y1 - th - 6)
        cv2.rectangle(out, (x1, top), (x1 + tw + 6, top + th + 6), colour, -1)
        cv2.putText(
            out, label, (x1 + 3, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, scale,
            (255, 255, 255), thickness, cv2.LINE_AA,
        )  # fmt: skip
    for line in ctx.text_lines:
        x1, y1, x2, y2 = line.box.as_list()
        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 255, 255), thickness + 1)
        cv2.rectangle(out, (x1, y1), (x2, y2), (40, 40, 40), 1)
    return out


@register_stage
class CardStage(Stage):
    name = "card"

    def run(self, ctx: SceneContext) -> None:
        cfg = self.config
        if cfg.card.draw_boxes:
            ctx.annotated = annotate(ctx)
        ctx.card = build_card(ctx, cfg.anonymise.strict, cfg.anonymise.method)

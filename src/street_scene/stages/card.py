"""Stage 6: assemble the JSON scene card and the annotated image."""

from __future__ import annotations

from collections import Counter

import cv2
import numpy as np

from street_scene import __version__
from street_scene.labels import COLOURS
from street_scene.stages.anonymise import redacted_fraction
from street_scene.stages.base import Stage, register_stage
from street_scene.types import Box, SceneContext

PRIVACY_NOTE = "Blurring is best-effort and not a legal anonymisation guarantee."


def _bgr(colour: str) -> tuple[int, int, int]:
    return int(colour[5:7], 16), int(colour[3:5], 16), int(colour[1:3], 16)


def build_card(ctx: SceneContext, strict: bool, method: str) -> dict:
    """Plain-dict scene card. Contains boxes and counts, never pixels or crops."""
    width, height = ctx.size
    kinds = Counter(r.kind for r in ctx.redactions)
    return {
        "schema_version": "1.2",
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
    """Draw the counted objects and the sign text on a copy of the (anonymised) image.

    Every object gets a box in the colour of its label. The name is written only where it
    fits: not on tiny boxes, and never on top of another name. The rest stays readable.
    """
    out = ctx.image.copy()
    h, w = out.shape[:2]
    line_width = max(2, round(min(h, w) / 360))
    scale = max(0.42, min(h, w) / 1500)
    weight = max(1, round(scale * 1.6))
    detections = sorted(ctx.detections or [], key=lambda d: -d.box.area)
    for det in detections:
        x1, y1, x2, y2 = det.box.as_list()
        cv2.rectangle(out, (x1, y1), (x2, y2), _bgr(COLOURS[det.label]), line_width, cv2.LINE_AA)
    taken: list[Box] = []
    for det in detections:
        (tw, th), base = cv2.getTextSize(det.label, cv2.FONT_HERSHEY_SIMPLEX, scale, weight)
        pad = max(3, round(th * 0.4))
        chip_w, chip_h = tw + 2 * pad, th + base + pad
        x1, y1, x2, _ = det.box.as_list()
        if (x2 - x1) < 0.45 * chip_w:
            continue
        left = min(max(0, x1), max(0, w - chip_w))
        top = y1 - chip_h if y1 >= chip_h else y1
        chip = Box(left, top, left + chip_w, top + chip_h)
        if any(chip.iou(other) > 0 for other in taken):
            continue
        taken.append(chip)
        colour = _bgr(COLOURS[det.label])
        dark_text = 0.114 * colour[0] + 0.587 * colour[1] + 0.299 * colour[2] > 150
        cv2.rectangle(out, (left, top), (left + chip_w, top + chip_h), colour, -1)
        cv2.putText(
            out, det.label, (left + pad, top + pad // 2 + th), cv2.FONT_HERSHEY_SIMPLEX, scale,
            (25, 25, 25) if dark_text else (255, 255, 255), weight, cv2.LINE_AA,
        )  # fmt: skip
    for line in ctx.text_lines:
        x1, y1, x2, y2 = line.box.as_list()
        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 255, 255), line_width + 1)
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

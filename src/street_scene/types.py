"""Small shared data types used by every stage."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Box:
    """Axis-aligned box in pixel coordinates (x1, y1 inclusive; x2, y2 exclusive)."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def expand(self, fraction: float) -> Box:
        """Grow the box by ``fraction`` of its size on every side."""
        dx, dy = self.width * fraction, self.height * fraction
        return Box(self.x1 - dx, self.y1 - dy, self.x2 + dx, self.y2 + dy)

    def clip(self, width: int, height: int) -> Box:
        return Box(
            min(max(self.x1, 0.0), float(width)),
            min(max(self.y1, 0.0), float(height)),
            min(max(self.x2, 0.0), float(width)),
            min(max(self.y2, 0.0), float(height)),
        )

    def to_int(self) -> tuple[int, int, int, int]:
        """Integer pixel box that fully covers the float box."""
        return (
            int(np.floor(self.x1)),
            int(np.floor(self.y1)),
            int(np.ceil(self.x2)),
            int(np.ceil(self.y2)),
        )

    def intersection(self, other: Box) -> float:
        w = min(self.x2, other.x2) - max(self.x1, other.x1)
        h = min(self.y2, other.y2) - max(self.y1, other.y1)
        return max(0.0, w) * max(0.0, h)

    def iou(self, other: Box) -> float:
        inter = self.intersection(other)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    def contains_point(self, x: float, y: float) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2

    def as_list(self) -> list[int]:
        return [round(self.x1), round(self.y1), round(self.x2), round(self.y2)]


@dataclass(frozen=True)
class Detection:
    """One detected object: a box, a class label and a confidence in [0, 1]."""

    box: Box
    label: str
    score: float


@dataclass(frozen=True)
class Redaction:
    """A region that was obfuscated, with the reason it was selected."""

    box: Box
    kind: str  # "face", "head_fallback", "person_strict", "plate", "plate_band"
    score: float | None = None


@dataclass(frozen=True)
class TextLine:
    """One recognised line of sign text."""

    text: str
    box: Box
    confidence: float
    raw_text: str | None = None  # before Turkish post-correction, when it changed


@dataclass
class SceneContext:
    """Mutable state handed from stage to stage.

    ``image`` is always the *current* working image (BGR, uint8). The anonymise stage
    replaces it with the redacted image and nothing keeps a reference to the pixels it
    received, so later stages and every output can only ever see redacted pixels.
    """

    image: np.ndarray
    source_name: str = "image"
    anonymised: bool = False
    detections: list[Detection] | None = None
    redactions: list[Redaction] = field(default_factory=list)
    enhancement: dict[str, Any] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    count_ranges: dict[str, list[int]] = field(default_factory=dict)
    composition: dict[str, Any] = field(default_factory=dict)
    text_lines: list[TextLine] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    card: dict[str, Any] = field(default_factory=dict)
    annotated: np.ndarray | None = None

    @property
    def size(self) -> tuple[int, int]:
        """(width, height) of the working image."""
        h, w = self.image.shape[:2]
        return w, h

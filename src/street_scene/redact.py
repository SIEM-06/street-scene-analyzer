"""Irreversible obfuscation and the classical licence-plate candidate finder."""

from __future__ import annotations

from collections.abc import Iterable

import cv2
import numpy as np

from street_scene.types import Box

FILL_COLOUR = (32, 32, 32)


def obfuscate(
    image: np.ndarray,
    boxes: Iterable[Box],
    method: str = "blur",
    mosaic_cells: int = 4,
) -> np.ndarray:
    """Return a copy of ``image`` with every box made unreadable.

    ``blur``: the region is averaged down to at most ``mosaic_cells`` cells along its short
    side and then smoothed. Whatever the input resolution, at most a handful of colour
    values survive per region, so the original detail cannot be recovered by sharpening.

    ``fill``: the region is replaced with a constant colour (nothing survives).

    Pixels outside the boxes are returned bit-for-bit unchanged.
    """
    if method not in ("blur", "fill"):
        raise ValueError(f"unknown obfuscation method: {method}")
    out = image.copy()
    h, w = image.shape[:2]
    for box in boxes:
        x1, y1, x2, y2 = box.clip(w, h).to_int()
        if x2 <= x1 or y2 <= y1:
            continue
        if method == "fill":
            out[y1:y2, x1:x2] = FILL_COLOUR
            continue
        region = out[y1:y2, x1:x2]
        rh, rw = region.shape[:2]
        cell = max(1.0, min(rh, rw) / float(mosaic_cells))
        small = cv2.resize(
            region,
            (max(1, round(rw / cell)), max(1, round(rh / cell))),
            interpolation=cv2.INTER_AREA,
        )
        coarse = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_LINEAR)
        kernel = max(3, int(cell) | 1)
        out[y1:y2, x1:x2] = cv2.GaussianBlur(coarse, (kernel, kernel), 0)
    return out


def lower_band(box: Box, top: float = 0.35) -> Box:
    """Lower part of a vehicle box, where front and rear plates normally sit."""
    return Box(box.x1, box.y1 + top * box.height, box.x2, box.y2)


def head_band(box: Box, fraction: float = 0.22) -> Box:
    """Top part of a person box (the head for an upright person)."""
    return Box(box.x1, box.y1, box.x2, box.y1 + fraction * box.height)


def _stroke_candidates(gray: np.ndarray) -> list[tuple[float, tuple[int, int, int, int]]]:
    """Blobs of dense vertical strokes (characters) merged by a wide closing."""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 5))
    strokes = cv2.max(
        cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel),
        cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel),
    )
    edges = cv2.GaussianBlur(np.abs(cv2.Sobel(strokes, cv2.CV_32F, 1, 0, ksize=3)), (5, 5), 0)
    peak = float(edges.max())
    if peak < 1e-3:
        return []
    edges8 = (edges / peak * 255).astype(np.uint8)
    closed = cv2.morphologyEx(
        edges8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (17, 3))
    )
    _, binary = cv2.threshold(closed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    scored = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if not _plate_shaped(w, h, gray.shape[1]):
            continue
        fill = cv2.contourArea(contour) / float(w * h)
        if fill < 0.4:
            continue
        density = float(edges8[y : y + h, x : x + w].mean()) / 255.0
        scored.append((density * fill * float(np.sqrt(w * h)), (x, y, w, h)))
    return scored


def _bright_rect_candidates(gray: np.ndarray) -> list[tuple[float, tuple[int, int, int, int]]]:
    """Bright, well-filled rectangles that contain vertical edges (a plate background)."""
    edges = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0))
    masks = (
        cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 31, -8),
        cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
    )
    scored = []
    for mask in masks:
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 7), np.uint8))
        contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if not _plate_shaped(w, h, gray.shape[1]):
                continue
            rectangularity = cv2.contourArea(contour) / float(w * h)
            if rectangularity < 0.6:
                continue
            scored.append(
                (rectangularity * float(edges[y : y + h, x : x + w].mean()), (x, y, w, h))
            )
    return scored


def _plate_shaped(w: int, h: int, crop_width: int) -> bool:
    """Size and aspect gate. Plates seen at an angle are close to square, so 1:1 is allowed."""
    if h < 6 or w < 12:
        return False
    return 1.0 <= w / h <= 6.5 and 0.05 <= w / crop_width <= 0.55


def plate_candidates(
    image: np.ndarray, vehicle: Box, per_cue: int = 2, search_top: float = 0.30
) -> list[Box]:
    """Find plate-like regions inside one vehicle box with classical image processing.

    Two cues are combined, each contributing its ``per_cue`` best regions from the lower
    part of the vehicle box: (1) blobs of dense vertical strokes, i.e. characters, and
    (2) bright well-filled rectangles containing vertical edges, i.e. a plate background.

    This is a weak detector and is not the default. On the Open Images plate benchmark it
    covers well under half of the plates (see reports/anonymisation_eval.json): it misses
    dirty, angled, distant, dark or partly hidden plates and fires on grilles, lights,
    stickers and lettering.
    """
    h, w = image.shape[:2]
    x1, y1, x2, y2 = vehicle.clip(w, h).to_int()
    if x2 - x1 < 24 or y2 - y1 < 24:
        return []
    y1 = int(y1 + search_top * (y2 - y1))
    crop = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    scale = 256.0 / crop.shape[1]
    work = cv2.resize(crop, (256, max(16, round(crop.shape[0] * scale))))
    found: list[Box] = []
    for scored in (_stroke_candidates(work), _bright_rect_candidates(work)):
        scored.sort(key=lambda item: -item[0])
        for _, (cx, cy, cw, ch) in scored[:per_cue]:
            found.append(
                Box(
                    x1 + cx / scale,
                    y1 + cy / scale,
                    x1 + (cx + cw) / scale,
                    y1 + (cy + ch) / scale,
                )
            )
    return found

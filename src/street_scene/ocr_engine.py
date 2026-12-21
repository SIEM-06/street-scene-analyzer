"""Tesseract wrapper for sign text (Apache-2.0 engine, ``tur`` + ``eng`` models).

Note on privacy: ``pytesseract`` hands the image to the ``tesseract`` binary through a
temporary file. In the pipeline the OCR stage runs strictly *after* anonymisation, so that
temporary file only ever contains redacted pixels.
"""

from __future__ import annotations

import os
import shutil
from typing import Protocol

import cv2
import numpy as np

from street_scene.types import Box, TextLine


class OcrEngine(Protocol):
    def read(self, image: np.ndarray) -> list[TextLine]:
        """Return recognised text lines for a BGR uint8 image."""
        ...


class OcrUnavailableError(RuntimeError):
    """Raised when the tesseract binary or a language pack is missing."""


def tesseract_available(languages: str = "tur+eng") -> bool:
    """True when the binary exists and every requested language pack is installed."""
    if shutil.which("tesseract") is None:
        return False
    try:
        import pytesseract

        installed = set(pytesseract.get_languages(config=""))
    except Exception:
        return False
    return all(lang in installed for lang in languages.split("+"))


MIN_WORD_CONFIDENCE = 30.0

# first-pass schedule: (tesseract page segmentation mode, invert polarity)
DEFAULT_PASSES: tuple[tuple[int, bool], ...] = ((3, False), (11, False), (11, True))


class TesseractEngine:
    """Line-level OCR in two passes.

    Pass 1 proposes text lines over the whole frame. No single Tesseract page segmentation
    mode works for every sign: automatic layout (``--psm 3``) finds text on clean plates
    but nothing in cluttered photos, sparse-text mode (``--psm 11``) does the opposite, so
    the default schedule runs both and also one inverted pass for light-on-dark signs.
    Short isolated words on a plate are often discarded by Tesseract's layout analysis
    altogether, so flat rectangular regions (:func:`plate_proposals`) are also cropped and
    read as a block (``--psm 6``). Pass 2 (``refine``) crops
    each candidate line, scales it to a comfortable text height and reads it again as a
    single line (``--psm 7``); the more confident reading wins.
    """

    def __init__(
        self,
        languages: str = "tur+eng",
        passes: tuple[tuple[int, bool], ...] = DEFAULT_PASSES,
        scale: float = 1.0,
        max_side: int = 1600,
        min_confidence: float = 70.0,
        refine: bool = False,
        max_refine: int = 12,
        max_plates: int = 8,
    ) -> None:
        self.languages = languages
        self.passes = passes
        self.scale = scale
        self.max_side = max_side
        self.min_confidence = min_confidence
        self.refine = refine
        self.max_refine = max_refine
        self.max_plates = max_plates
        # Tesseract's OpenMP build can be dramatically slower when it oversubscribes
        # cores (seen here: 94 s vs 0.7 s per image); one thread is the documented cure.
        os.environ.setdefault("OMP_THREAD_LIMIT", "1")

    def _lines(self, gray: np.ndarray, psm: int) -> list[TextLine]:
        import pytesseract

        try:
            data = pytesseract.image_to_data(
                gray,
                lang=self.languages,
                config=f"--psm {psm}",
                output_type=pytesseract.Output.DICT,
            )
        except pytesseract.TesseractNotFoundError as error:
            raise OcrUnavailableError("the tesseract binary is not installed") from error
        except pytesseract.TesseractError as error:
            raise OcrUnavailableError(f"tesseract failed: {error}") from error
        groups: dict[tuple[int, int, int], list[int]] = {}
        for i, word in enumerate(data["text"]):
            # drop empty boxes, very uncertain words and pure punctuation (plate borders
            # and bolts are typically read as "|", "=" or ">")
            if float(data["conf"][i]) >= MIN_WORD_CONFIDENCE and any(c.isalnum() for c in word):
                key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
                groups.setdefault(key, []).append(i)
        lines: list[TextLine] = []
        for indices in groups.values():
            indices.sort(key=lambda i: data["left"][i])
            text = " ".join(data["text"][i].strip() for i in indices)
            confidence = float(np.mean([float(data["conf"][i]) for i in indices]))
            x1 = min(data["left"][i] for i in indices)
            y1 = min(data["top"][i] for i in indices)
            x2 = max(data["left"][i] + data["width"][i] for i in indices)
            y2 = max(data["top"][i] + data["height"][i] for i in indices)
            lines.append(TextLine(text=text, box=Box(x1, y1, x2, y2), confidence=confidence))
        return lines

    def _read_plates(self, gray: np.ndarray) -> list[TextLine]:
        """Read every rectangular sign-plate proposal as one block of text."""
        lines: list[TextLine] = []
        for plate in plate_proposals(gray, self.max_plates):
            x1, y1, x2, y2 = plate.to_int()
            crop = gray[y1:y2, x1:x2]
            zoom = float(np.clip(120.0 / crop.shape[0], 1.0, 3.0))
            if zoom > 1.0:
                crop = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
            found = [
                line
                for line in self._lines(crop, psm=6)
                if line.confidence >= self.min_confidence and looks_like_text(line.text)
            ]
            if not found:
                found = self._lines(255 - crop, psm=6)
            for line in found:
                b = line.box
                box = Box(x1 + b.x1 / zoom, y1 + b.y1 / zoom, x1 + b.x2 / zoom, y1 + b.y2 / zoom)
                lines.append(TextLine(line.text, box, line.confidence))
        return lines

    def _reread(self, gray: np.ndarray, line: TextLine) -> TextLine:
        """Second pass: crop one candidate line, normalise its height, read it as one line."""
        h, w = gray.shape[:2]
        x1, y1, x2, y2 = line.box.clip(w, h).to_int()
        pad = max(4, int(0.35 * (y2 - y1)))
        x1, y1, x2, y2 = max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)
        crop = gray[y1:y2, x1:x2]
        if crop.shape[0] < 6 or crop.shape[1] < 6:
            return line
        zoom = float(np.clip(64.0 / crop.shape[0], 0.5, 4.0))
        interp = cv2.INTER_CUBIC if zoom > 1 else cv2.INTER_AREA
        crop = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=interp)
        best = line
        for variant in (crop, 255 - crop):
            for candidate in self._lines(variant, psm=7):
                if candidate.confidence > best.confidence and looks_like_text(candidate.text):
                    best = TextLine(candidate.text, line.box, candidate.confidence)
        return best

    def read(self, image: np.ndarray) -> list[TextLine]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        h, w = gray.shape[:2]
        factor = min(self.scale, self.max_side / max(h, w))
        if abs(factor - 1.0) > 1e-6:
            interp = cv2.INTER_CUBIC if factor > 1 else cv2.INTER_AREA
            gray = cv2.resize(gray, (round(w * factor), round(h * factor)), interpolation=interp)
        candidates: list[TextLine] = []
        for psm, invert in self.passes:
            candidates += self._lines(255 - gray if invert else gray, psm)
        if self.max_plates > 0:
            candidates += self._read_plates(gray)
        if self.refine:
            # keep weak candidates for the second look, strongest first
            pool = select_lines(candidates, min(30.0, self.min_confidence))[: self.max_refine]
            candidates = [self._reread(gray, line) for line in pool]
        return [
            TextLine(
                line.text,
                Box(
                    line.box.x1 / factor,
                    line.box.y1 / factor,
                    line.box.x2 / factor,
                    line.box.y2 / factor,
                ),
                line.confidence,
            )
            for line in select_lines(candidates, self.min_confidence)
        ]


def plate_proposals(gray: np.ndarray, max_proposals: int = 8) -> list[Box]:
    """Flat, roughly rectangular regions that could be sign plates (largest first).

    Classical and deliberately simple: Canny edges, closed contours, and a rectangularity
    test (contour area over bounding-box area). It finds plates that face the camera with a
    visible outline; it does not find text painted on walls, awnings or curved surfaces.
    """
    h, w = gray.shape[:2]
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    found: list[Box] = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        x, y, cw, ch = cv2.boundingRect(contour)
        area = cw * ch
        if cw < 40 or ch < 16 or area < 0.003 * w * h or area > 0.7 * w * h:
            continue
        if cv2.contourArea(contour) / area < 0.7:
            continue
        box = Box(x, y, x + cw, y + ch)
        if any(box.iou(other) > 0.9 for other in found):
            continue
        found.append(box)
        if len(found) >= max_proposals:
            break
    return found


def looks_like_text(text: str) -> bool:
    """Reject OCR noise: need three or more letters/digits and mostly alphanumeric content."""
    compact = text.replace(" ", "")
    alnum = sum(ch.isalnum() for ch in compact)
    return alnum >= 3 and alnum / max(1, len(compact)) >= 0.7


def select_lines(candidates: list[TextLine], min_confidence: float) -> list[TextLine]:
    """Confidence filter plus overlap suppression (the two polarities often both fire)."""
    kept: list[TextLine] = []
    for line in sorted(candidates, key=lambda item: -item.confidence):
        if line.confidence < min_confidence or not looks_like_text(line.text):
            continue
        overlaps = any(
            line.box.intersection(other.box) / max(1.0, min(line.box.area, other.box.area)) > 0.4
            for other in kept
        )
        if not overlaps:
            kept.append(line)
    kept.sort(key=lambda item: (item.box.y1, item.box.x1))
    return kept

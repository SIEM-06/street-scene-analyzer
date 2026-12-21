"""YuNet face detector (BSD-3-Clause weights) decoded by hand on ONNX Runtime.

Detection only: the network outputs boxes and five landmarks. Landmarks are discarded and
no embedding, crop or identity feature is ever computed or stored.

Small faces are the hard case in street photos, so besides the usual single pass the
detector can run a multi-scale schedule: a full-image pass, native-resolution overlapping
tiles, and optionally 2x up-scaled tiles. All passes are merged with NMS.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from street_scene.detectors.base import make_session, nms
from street_scene.types import Box, Detection

_STRIDES = (8, 16, 32)

# (kind, value): ("full", max_side) or ("tiles", zoom factor applied before tiling)
Pass = tuple[str, float]
SCHEDULES: dict[str, tuple[Pass, ...]] = {
    "single": (("full", 640),),
    "tiles": (("full", 640), ("tiles", 1.0)),
    "tiles+zoom": (("full", 640), ("tiles", 1.0), ("tiles", 2.0)),
}


def decode_yunet(
    outputs: Sequence[np.ndarray], height: int, width: int, score_threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    """Decode raw YuNet heads into boxes (x1, y1, x2, y2 in network pixels) and scores."""
    all_boxes, all_scores = [], []
    for i, stride in enumerate(_STRIDES):
        cls = outputs[i][0, :, 0]
        obj = outputs[3 + i][0, :, 0]
        reg = outputs[6 + i][0]
        cols, rows = width // stride, height // stride
        score = np.sqrt(np.clip(cls, 0.0, 1.0) * np.clip(obj, 0.0, 1.0))
        idx = np.nonzero(score >= score_threshold)[0]
        if idx.size == 0:
            continue
        r, c = idx // cols, idx % cols
        assert rows * cols == cls.shape[0], "YuNet head size does not match the input shape"
        cx = (c + reg[idx, 0]) * stride
        cy = (r + reg[idx, 1]) * stride
        w = np.exp(reg[idx, 2]) * stride
        h = np.exp(reg[idx, 3]) * stride
        all_boxes.append(np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1))
        all_scores.append(score[idx])
    if not all_boxes:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)
    return np.concatenate(all_boxes).astype(np.float32), np.concatenate(all_scores).astype(
        np.float32
    )


def tile_origins(length: int, tile: int, overlap: float) -> list[int]:
    """Start offsets of overlapping tiles that cover ``length`` completely."""
    if length <= tile:
        return [0]
    step = max(1, int(tile * (1.0 - overlap)))
    origins = list(range(0, length - tile, step))
    origins.append(length - tile)
    return origins


class YuNetFaceDetector:
    """Face detector with an optional multi-scale / tiled schedule."""

    def __init__(
        self,
        model_path: str | Path,
        tile_size: int = 640,
        tile_overlap: float = 0.25,
        nms_iou: float = 0.3,
        intra_op_threads: int = 0,
        max_tile_side: int = 2560,
    ) -> None:
        self._session = make_session(str(model_path), intra_op_threads)
        self._input = self._session.get_inputs()[0].name
        self.tile_size = tile_size
        self.tile_overlap = tile_overlap
        self.nms_iou = nms_iou
        self.max_tile_side = max_tile_side

    def _infer(self, image: np.ndarray, score_threshold: float) -> tuple[np.ndarray, np.ndarray]:
        """Run the network on one image, padding to a multiple of 32."""
        h, w = image.shape[:2]
        ph, pw = -(-h // 32) * 32, -(-w // 32) * 32
        if (ph, pw) != (h, w):
            image = cv2.copyMakeBorder(image, 0, ph - h, 0, pw - w, cv2.BORDER_CONSTANT, value=0)
        blob = image.astype(np.float32).transpose(2, 0, 1)[None]
        outputs = self._session.run(None, {self._input: blob})
        return decode_yunet(outputs, ph, pw, score_threshold)

    def _full_pass(self, image: np.ndarray, max_side: int, thr: float):
        h, w = image.shape[:2]
        scale = min(1.0, max_side / max(h, w))
        resized = (
            cv2.resize(image, (max(32, round(w * scale)), max(32, round(h * scale))))
            if scale < 1.0
            else image
        )
        boxes, scores = self._infer(resized, thr)
        return boxes / scale, scores

    def _tile_pass(self, image: np.ndarray, zoom: float, thr: float):
        h, w = image.shape[:2]
        # never work on more pixels than max_tile_side allows; keeps cost bounded
        zoom = min(zoom, self.max_tile_side / max(h, w))
        if zoom <= 0:
            return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)
        work = image
        if abs(zoom - 1.0) > 1e-6:
            interp = cv2.INTER_CUBIC if zoom > 1 else cv2.INTER_AREA
            work = cv2.resize(image, (round(w * zoom), round(h * zoom)), interpolation=interp)
        wh, ww = work.shape[:2]
        if zoom <= 1.0 and wh <= self.tile_size and ww <= self.tile_size:
            # a single native tile would repeat the full pass
            return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)
        boxes_all, scores_all = [], []
        for oy in tile_origins(wh, self.tile_size, self.tile_overlap):
            for ox in tile_origins(ww, self.tile_size, self.tile_overlap):
                tile = work[oy : oy + self.tile_size, ox : ox + self.tile_size]
                boxes, scores = self._infer(tile, thr)
                if len(boxes):
                    boxes = boxes + np.array([ox, oy, ox, oy], np.float32)
                    boxes_all.append(boxes / zoom)
                    scores_all.append(scores)
        if not boxes_all:
            return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)
        return np.concatenate(boxes_all), np.concatenate(scores_all)

    def detect_with_passes(
        self, image: np.ndarray, score_threshold: float, passes: Sequence[Pass]
    ) -> list[Detection]:
        boxes_all, scores_all = [], []
        for kind, value in passes:
            if kind == "full":
                boxes, scores = self._full_pass(image, int(value), score_threshold)
            elif kind == "tiles":
                boxes, scores = self._tile_pass(image, float(value), score_threshold)
            else:  # pragma: no cover - programming error
                raise ValueError(f"unknown pass kind: {kind}")
            boxes_all.append(boxes)
            scores_all.append(scores)
        boxes = np.concatenate(boxes_all)
        scores = np.concatenate(scores_all)
        h, w = image.shape[:2]
        detections = []
        for i in nms(boxes, scores, self.nms_iou):
            box = Box(*map(float, boxes[i])).clip(w, h)
            if box.width >= 2 and box.height >= 2:
                detections.append(Detection(box, "face", float(scores[i])))
        return detections

    def detect(
        self, image: np.ndarray, score_threshold: float, schedule: str = "tiles"
    ) -> list[Detection]:
        return self.detect_with_passes(image, score_threshold, SCHEDULES[schedule])

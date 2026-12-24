"""YOLOX-l, the object detector of v0.2, kept only as the baseline of the evaluation.

Apache-2.0 code and weights, 80 COCO classes.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import numpy as np

from street_scene.detectors.base import make_session, nms
from street_scene.models import models_dir, sha256_of
from street_scene.types import Box, Detection

COCO_CLASSES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)  # fmt: skip

_STRIDES = (8, 16, 32)
SPEC = {
    "url": "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_l.onnx",
    "sha256": "7860ae79de6c89a3c1eb72ae9a2756c0ccfbe04b7791bb5880afabd97855a411",
}
TO_STREET = {"train": "tram or train", "stop sign": "traffic sign"}


def fetch_yolox(directory: Path | None = None) -> Path:
    target = models_dir(directory) / "yolox_l.onnx"
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(SPEC["url"], target)
    if sha256_of(target) != SPEC["sha256"]:
        raise RuntimeError(f"checksum mismatch for {target}")
    return target


def _name(class_id: int) -> str:
    return TO_STREET.get(COCO_CLASSES[class_id], COCO_CLASSES[class_id])


def letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, float]:
    """Resize keeping aspect ratio, pad bottom/right with grey 114 (YOLOX convention)."""
    h, w = image.shape[:2]
    ratio = min(size / h, size / w)
    resized = cv2.resize(
        image, (max(1, round(w * ratio)), max(1, round(h * ratio))), interpolation=cv2.INTER_LINEAR
    )
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[: resized.shape[0], : resized.shape[1]] = resized
    return canvas, ratio


def decode_yolox(raw: np.ndarray, size: int) -> np.ndarray:
    """Turn the raw (N, 85) head into absolute cx, cy, w, h in network pixels."""
    grids, strides = [], []
    for stride in _STRIDES:
        n = size // stride
        xv, yv = np.meshgrid(np.arange(n), np.arange(n))
        grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
        strides.append(np.full((n * n, 1), stride))
    grid = np.concatenate(grids).astype(np.float32)
    stride = np.concatenate(strides).astype(np.float32)
    out = raw.copy()
    out[:, :2] = (out[:, :2] + grid) * stride
    out[:, 2:4] = np.exp(out[:, 2:4]) * stride
    return out


class YoloxDetector:
    """COCO object detector. Scores are objectness x class probability."""

    def __init__(
        self,
        model_path: str | Path,
        input_size: int = 640,
        nms_iou: float = 0.45,
        intra_op_threads: int = 0,
    ) -> None:
        self._session = make_session(str(model_path), intra_op_threads)
        self._input = self._session.get_inputs()[0].name
        self.input_size = input_size
        self.nms_iou = nms_iou

    def detect(self, image: np.ndarray, score_threshold: float) -> list[Detection]:
        h, w = image.shape[:2]
        canvas, ratio = letterbox(image, self.input_size)
        blob = canvas.astype(np.float32).transpose(2, 0, 1)[None]
        raw = self._session.run(None, {self._input: blob})[0][0]
        pred = decode_yolox(raw, self.input_size)
        class_scores = pred[:, 4:5] * pred[:, 5:]
        class_ids = class_scores.argmax(1)
        scores = class_scores[np.arange(len(class_ids)), class_ids]
        mask = scores >= score_threshold
        pred, scores, class_ids = pred[mask], scores[mask], class_ids[mask]
        if len(pred) == 0:
            return []
        boxes = np.empty((len(pred), 4), np.float32)
        boxes[:, 0] = pred[:, 0] - pred[:, 2] / 2
        boxes[:, 1] = pred[:, 1] - pred[:, 3] / 2
        boxes[:, 2] = pred[:, 0] + pred[:, 2] / 2
        boxes[:, 3] = pred[:, 1] + pred[:, 3] / 2
        boxes /= ratio
        detections: list[Detection] = []
        for class_id in np.unique(class_ids):
            sel = np.nonzero(class_ids == class_id)[0]
            for k in nms(boxes[sel], scores[sel], self.nms_iou):
                i = sel[k]
                box = Box(*map(float, boxes[i])).clip(w, h)
                if box.area > 0:
                    detections.append(Detection(box, _name(int(class_id)), float(scores[i])))
        detections.sort(key=lambda d: -d.score)
        return detections

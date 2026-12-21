"""Detector interfaces and shared helpers.

The pipeline only depends on these two protocols, so tests (and CI, which has no model
files) can plug in stub detectors.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from street_scene.types import Detection


class FaceDetector(Protocol):
    def detect(
        self, image: np.ndarray, score_threshold: float, schedule: str = "tiles"
    ) -> list[Detection]:
        """Return face detections (label ``"face"``) for a BGR uint8 image.

        ``schedule`` is one of ``"single"``, ``"tiles"`` or ``"tiles+zoom"``.
        """
        ...


class ObjectDetector(Protocol):
    def detect(self, image: np.ndarray, score_threshold: float) -> list[Detection]:
        """Return object detections with COCO class names for a BGR uint8 image."""
        ...


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Greedy non-maximum suppression. ``boxes`` is (N, 4) as x1, y1, x2, y2."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        if rest.size == 0:
            break
        w = np.maximum(0.0, np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]))
        h = np.maximum(0.0, np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]))
        inter = w * h
        iou = inter / np.maximum(areas[i] + areas[rest] - inter, 1e-9)
        order = rest[iou <= iou_threshold]
    return keep


def make_session(path: str, intra_op_threads: int = 0):
    """Create a CPU ONNX Runtime session."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    if intra_op_threads > 0:
        options.intra_op_num_threads = intra_op_threads
    options.log_severity_level = 3
    return ort.InferenceSession(path, sess_options=options, providers=["CPUExecutionProvider"])

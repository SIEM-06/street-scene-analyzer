"""D-FINE object detector (Apache-2.0 code, trained on Objects365) on ONNX Runtime."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from street_scene.detectors.base import make_session, nms
from street_scene.labels import OBJECTS365_IDS, ONE_OF, TAXI
from street_scene.taxi import is_taxi
from street_scene.types import Box, Detection

INPUT_SIZE = 640
SAME_OBJECT_IOU = 0.8  # two *different* labels on (nearly) the same box are one object


def street_scores(scores: np.ndarray) -> np.ndarray:
    """(N, 366) Objects365 scores -> (N, labels): the best class of every street label."""
    return np.stack([scores[:, ids].max(axis=1) for ids in OBJECTS365_IDS.values()], axis=1)


def drop_repeats(detections: list[Detection]) -> list[Detection]:
    """Keep the best label when labels that exclude each other share one box."""
    group = {label: i for i, labels in enumerate(ONE_OF) for label in labels}
    kept: list[Detection] = []
    for det in sorted(detections, key=lambda d: -d.score):
        mine = group.get(det.label)
        if mine is None or not any(
            group.get(k.label) == mine and k.box.iou(det.box) > SAME_OBJECT_IOU for k in kept
        ):
            kept.append(det)
    return kept


class DFineDetector:
    """Street objects in a BGR image, with the labels of ``street_scene.labels``."""

    def __init__(
        self, model_path: str | Path, nms_iou: float = 0.7, intra_op_threads: int = 0
    ) -> None:
        self._session = make_session(str(model_path), intra_op_threads)
        self.nms_iou = nms_iou

    def detect(self, image: np.ndarray, score_threshold: float) -> list[Detection]:
        h, w = image.shape[:2]
        # The network was trained on photos squeezed to a square, so no letterboxing.
        square = cv2.resize(image, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
        blob = square[:, :, ::-1].astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        raw_scores, raw_boxes = self._session.run(None, {"images": blob})
        scores = street_scores(raw_scores[0])
        centre, size = raw_boxes[0][:, :2], raw_boxes[0][:, 2:]
        boxes = np.concatenate((centre - size / 2, centre + size / 2), axis=1)
        boxes *= np.array([w, h, w, h], np.float32)
        found: list[Detection] = []
        for column, label in enumerate(OBJECTS365_IDS):
            rows = np.flatnonzero(scores[:, column] >= score_threshold)
            for k in nms(boxes[rows], scores[rows, column], self.nms_iou):
                box = Box(*map(float, boxes[rows[k]])).clip(w, h)
                if box.area <= 0:
                    continue
                name = TAXI if label == "car" and is_taxi(image, box) else label
                found.append(Detection(box, name, float(scores[rows[k], column])))
        return drop_repeats(found)

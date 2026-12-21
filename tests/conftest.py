"""Shared fixtures: stub detectors so no model file or network is ever needed."""

from __future__ import annotations

import numpy as np
import pytest

from street_scene.config import PipelineConfig
from street_scene.models import MODELS, models_dir
from street_scene.ocr_engine import tesseract_available
from street_scene.pipeline import Pipeline
from street_scene.synth import SyntheticScene, make_street_scene
from street_scene.types import Box, Detection, TextLine


class StubFaceDetector:
    """Returns the faces it was given, as if detected with the given score."""

    def __init__(self, boxes: list[Box], score: float = 0.9) -> None:
        self.boxes, self.score, self.calls = boxes, score, 0
        self.schedules: list[str] = []

    def detect(self, image, score_threshold, schedule="tiles"):
        self.schedules.append(schedule)
        self.calls += 1
        if self.score < score_threshold:
            return []
        return [Detection(box, "face", self.score) for box in self.boxes]


class StubObjectDetector:
    def __init__(self, detections: list[Detection]) -> None:
        self.detections, self.calls = detections, 0

    def detect(self, image, score_threshold):
        self.calls += 1
        return [d for d in self.detections if d.score >= score_threshold]


class StubOcr:
    def __init__(self, lines: list[TextLine] | None = None) -> None:
        self.lines = lines or []
        self.seen: list[np.ndarray] = []

    def read(self, image):
        self.seen.append(image.copy())
        return list(self.lines)


def scene_detections(scene: SyntheticScene) -> list[Detection]:
    return [Detection(b, "person", 0.9) for b in scene.persons] + [
        Detection(b, "car", 0.85) for b in scene.vehicles
    ]


@pytest.fixture
def scene() -> SyntheticScene:
    return make_street_scene(np.random.default_rng(42))


@pytest.fixture
def stub_pipeline(scene):
    """A full pipeline wired to ground-truth stubs for ``scene``."""

    def build(config: PipelineConfig | None = None, **overrides) -> Pipeline:
        ocr = overrides.pop("ocr_engine", None) or StubOcr(
            [TextLine("İSTİKLAL CADDESİ", Box(10, 10, 200, 40), 91.0)]
        )
        return Pipeline(
            config or PipelineConfig(),
            face_detector=overrides.pop("face_detector", StubFaceDetector(scene.faces)),
            object_detector=overrides.pop(
                "object_detector", StubObjectDetector(scene_detections(scene))
            ),
            ocr_engine=ocr,
        )

    return build


def models_present() -> bool:
    return all((models_dir() / spec.filename).is_file() for spec in MODELS.values())


def pytest_collection_modifyitems(config, items):
    have_models = models_present()
    have_tesseract = tesseract_available("tur+eng")
    for item in items:
        if "models" in item.keywords and not have_models:
            item.add_marker(pytest.mark.skip(reason="ONNX models not downloaded"))
        if "tesseract" in item.keywords and not have_tesseract:
            item.add_marker(pytest.mark.skip(reason="tesseract with tur+eng not installed"))

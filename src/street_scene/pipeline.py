"""The pipeline: builds the enabled stages from the configuration and runs them in order."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from street_scene.config import STAGE_ORDER, PipelineConfig
from street_scene.detectors.base import FaceDetector, ObjectDetector
from street_scene.models import DETECTOR_MODELS, model_path
from street_scene.ocr_engine import OcrEngine
from street_scene.stages import STAGE_REGISTRY, Stage
from street_scene.types import SceneContext

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


class PrivacyError(RuntimeError):
    """Raised when a request would produce output from non-anonymised pixels."""


class Resources:
    """Lazily created detectors and OCR engine, shared by all stages.

    Anything passed in explicitly is used as is, which is how tests inject stubs.
    """

    def __init__(
        self,
        config: PipelineConfig,
        face_detector: FaceDetector | None = None,
        object_detector: ObjectDetector | None = None,
        ocr_engine: OcrEngine | None = None,
    ) -> None:
        self._config = config
        self._face = face_detector
        self._objects = object_detector
        self._ocr = ocr_engine

    @property
    def face_detector(self) -> FaceDetector:
        if self._face is None:
            from street_scene.detectors.yunet import YuNetFaceDetector

            cfg = self._config
            self._face = YuNetFaceDetector(
                model_path("face", cfg.models.dir),
                tile_size=cfg.anonymise.tile_size,
                tile_overlap=cfg.anonymise.tile_overlap,
                intra_op_threads=cfg.models.intra_op_threads,
            )
        return self._face

    @property
    def object_detector(self) -> ObjectDetector:
        if self._objects is None:
            from street_scene.detectors.yolox import YoloxDetector

            cfg = self._config
            self._objects = YoloxDetector(
                model_path(DETECTOR_MODELS[cfg.models.detector], cfg.models.dir),
                nms_iou=cfg.count.nms_iou,
                intra_op_threads=cfg.models.intra_op_threads,
            )
        return self._objects

    @property
    def ocr_engine(self) -> OcrEngine:
        if self._ocr is None:
            from street_scene.ocr_engine import TesseractEngine

            cfg = self._config.ocr
            self._ocr = TesseractEngine(
                languages=cfg.languages, max_side=cfg.max_side, min_confidence=cfg.min_confidence
            )
        return self._ocr


class Pipeline:
    """enhance -> anonymise -> count -> compose -> ocr -> card."""

    def __init__(
        self,
        config: PipelineConfig | None = None,
        *,
        face_detector: FaceDetector | None = None,
        object_detector: ObjectDetector | None = None,
        ocr_engine: OcrEngine | None = None,
    ) -> None:
        self.config = config or PipelineConfig()
        if not self.config.anonymise.enabled and not self.config.allow_unanonymised_output:
            raise PrivacyError(
                "the anonymise stage is disabled; refusing to build a pipeline that would "
                "output original pixels. Set allow_unanonymised_output: true to override."
            )
        self.resources = Resources(self.config, face_detector, object_detector, ocr_engine)
        self.stages: list[Stage] = [
            STAGE_REGISTRY[name](self.config, self.resources)
            for name in STAGE_ORDER
            if getattr(self.config, name).enabled
        ]

    @property
    def stage_names(self) -> list[str]:
        return [stage.name for stage in self.stages]

    def warm_up(self) -> None:
        """Load the models now instead of on the first image."""
        names = self.stage_names
        if "anonymise" in names:
            _ = self.resources.face_detector
        if "anonymise" in names or "count" in names:
            _ = self.resources.object_detector

    def run(self, image: np.ndarray, source_name: str = "image") -> SceneContext:
        """Run every enabled stage on a BGR uint8 image."""
        if image is None or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("expected a BGR uint8 image of shape (H, W, 3)")
        ctx = SceneContext(image=image, source_name=source_name)
        for stage in self.stages:
            stage(ctx)
        if ctx.card:
            ctx.card["timings_ms"] = {
                **ctx.timings_ms,
                "total": round(sum(ctx.timings_ms.values()), 2),
            }
        return ctx

    def run_bytes(self, data: bytes, source_name: str = "upload") -> SceneContext:
        """Decode an encoded image held in memory and run the pipeline on it."""
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("could not decode the image")
        return self.run(image, source_name)

    def run_file(self, path: str | Path) -> SceneContext:
        path = Path(path)
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"could not read image: {path}")
        return self.run(image, path.name)


def encode_jpeg(image: np.ndarray, quality: int = 90) -> bytes:
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:  # pragma: no cover - OpenCV failure
        raise RuntimeError("JPEG encoding failed")
    return buffer.tobytes()


def write_outputs(ctx: SceneContext, out_dir: str | Path, quality: int = 90) -> dict[str, Path]:
    """Write the anonymised image, the annotated image and the card. Never the input.

    Refuses to write images when the context was not anonymised.
    """
    if not ctx.anonymised:
        raise PrivacyError("refusing to write images that did not pass the anonymise stage")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(ctx.source_name).stem
    written: dict[str, Path] = {}
    written["anonymised"] = out_dir / f"{stem}.anonymised.jpg"
    written["anonymised"].write_bytes(encode_jpeg(ctx.image, quality))
    if ctx.annotated is not None:
        written["annotated"] = out_dir / f"{stem}.annotated.jpg"
        written["annotated"].write_bytes(encode_jpeg(ctx.annotated, quality))
    if ctx.card:
        written["card"] = out_dir / f"{stem}.card.json"
        written["card"].write_text(
            json.dumps(ctx.card, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return written


def list_images(path: str | Path) -> list[Path]:
    """A single image, or every image directly inside a directory (sorted)."""
    path = Path(path)
    if path.is_dir():
        return sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if path.is_file():
        return [path]
    raise FileNotFoundError(path)

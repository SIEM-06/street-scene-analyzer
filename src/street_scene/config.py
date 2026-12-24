"""Pipeline configuration: one pydantic model per stage, loadable from YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from street_scene.labels import LABELS

STAGE_ORDER = ("enhance", "anonymise", "count", "compose", "ocr", "card")


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = True


class EnhanceConfig(_Section):
    """Thresholds of the quality diagnostic. An operation runs only when its test fires."""

    dark_mean: float = Field(0.25, description="apply gamma when mean luma is below this")
    target_mean: float = Field(0.45, description="gamma is solved to reach this mean luma")
    low_contrast_spread: float = Field(
        0.35, description="apply CLAHE when the p5..p95 luma spread is below this"
    )
    haze_score: float = Field(0.30, description="dehaze when the haze score exceeds this")
    noise_sigma: float = Field(6.0, description="denoise when estimated sigma (0-255) exceeds this")
    cast_strength: float = Field(0.32, description="white-balance above this grey-world deviation")
    force_all: bool = Field(False, description="ablation only: run every operation")


class AnonymiseConfig(_Section):
    face_score: float = Field(0.30, description="face threshold, deliberately low for recall")
    confident_face_score: float = Field(
        0.60, description="a face at or above this score counts as 'certain' for strict mode"
    )
    face_schedule: Literal["single", "tiles", "tiles+zoom"] = Field(
        "tiles",
        description="single = one full-image pass; tiles = plus overlapping native-resolution "
        "tiles; tiles+zoom = plus 2x up-scaled tiles (slowest, used automatically by strict)",
    )
    tile_size: int = 640
    tile_overlap: float = 0.25
    face_margin: float = Field(0.25, description="grow each face box by this fraction per side")
    ignore_faces_on_traffic_lights: bool = Field(
        True,
        description="drop weak face detections centred on a detected traffic light (the "
        "round lamps are the detector's most common false positive in street scenes)",
    )
    head_fallback: bool = Field(
        True, description="redact the head band of person boxes that have no detected face"
    )
    head_band: float = Field(0.22, description="top fraction of a person box treated as the head")
    strict: bool = Field(
        False,
        description="redact whole person boxes without a certain face; zoomed face tiles; "
        "band and heuristic plate regions together",
    )
    person_score: float = Field(0.25, description="person threshold used for the fallbacks")
    vehicle_score: float = Field(0.25, description="vehicle threshold used for the plate step")
    plates: Literal["off", "heuristic", "band", "heuristic+band"] = Field(
        "band",
        description="band = redact the lower band of every vehicle box (conservative, the "
        "default); heuristic = classical plate candidates only (weak, see the model card); "
        "heuristic+band = band only when the heuristic finds nothing",
    )
    plate_band_top: float = Field(
        0.35, description="the band starts this far down the vehicle box (0 = top)"
    )
    method: Literal["blur", "fill"] = Field(
        "blur", description="blur = coarse mosaic then Gaussian; fill = solid colour"
    )
    mosaic_cells: int = Field(4, description="mosaic cells along the short side of a region")


class CountConfig(_Section):
    score: float = Field(0.5, description="confidence threshold for labels not listed below")
    class_scores: dict[str, float] = Field(
        default_factory=lambda: {
            "person": 0.5,
            "car": 0.6,
            "taxi": 0.6,
            "minibus or van": 0.6,
            "bus": 0.6,
            "truck": 0.65,
            "ambulance": 0.6,
            "motorcycle": 0.55,
            "bicycle": 0.45,
            "traffic light": 0.7,
            "traffic sign": 0.65,
            "street light": 0.5,
            "bin": 0.65,
            "dog": 0.6,
        },
        description="threshold per label, each chosen for the lowest count error on the dev "
        "half of the counting benchmark, see reports/counting_eval.json",
    )
    nms_iou: float = Field(0.7, description="boxes of one label that overlap more are one object")
    classes: list[str] = Field(
        default_factory=lambda: list(LABELS), description="labels on the scene card"
    )

    def threshold(self, label: str) -> float:
        """Lowest confidence at which an object of this class is counted."""
        return self.class_scores.get(label, self.score)

    @property
    def lowest_threshold(self) -> float:
        return min(self.threshold(label) for label in self.classes)


class ComposeConfig(_Section):
    work_width: int = Field(320, description="the heuristic runs on a copy resized to this width")


class OcrConfig(_Section):
    languages: str = Field("tur+eng", description="tesseract language string")
    min_confidence: float = Field(70.0, description="drop lines below this mean confidence")
    post_correct: Literal["off", "skeleton", "skeleton+fuzzy"] = Field(
        "off",
        description="Turkish lexicon post-correction: skeleton = restore diacritics when the "
        "ASCII skeleton matches one lexicon word; +fuzzy = also accept one edit",
    )
    max_side: int = Field(1600, description="downscale larger images before OCR")
    skip_vehicle_regions: bool = Field(
        True, description="never report text that lies inside a vehicle box"
    )


class CardConfig(_Section):
    draw_boxes: bool = True
    jpeg_quality: int = 90


class ModelsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dir: str = Field("models", description="directory that holds the downloaded ONNX files")
    detector: Literal["accurate", "fast"] = Field(
        "accurate",
        description="accurate = D-FINE-L; fast = D-FINE-S, under half the time and slightly "
        "less exact counts (download it with: street-scene models --fast)",
    )
    intra_op_threads: int = Field(0, description="0 lets onnxruntime decide")


class PipelineConfig(BaseModel):
    """Top-level configuration. Unknown keys are rejected so typos fail loudly."""

    model_config = ConfigDict(extra="forbid")
    enhance: EnhanceConfig = Field(default_factory=EnhanceConfig)
    anonymise: AnonymiseConfig = Field(default_factory=AnonymiseConfig)
    count: CountConfig = Field(default_factory=CountConfig)
    compose: ComposeConfig = Field(default_factory=ComposeConfig)
    ocr: OcrConfig = Field(default_factory=OcrConfig)
    card: CardConfig = Field(default_factory=CardConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    allow_unanonymised_output: bool = Field(
        False,
        description="safety interlock: with anonymise disabled the pipeline refuses to "
        "produce an output image unless this is set explicitly",
    )

    @classmethod
    def from_yaml(cls, path: str | Path) -> PipelineConfig:
        with open(path, encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        return cls.model_validate(data)

    def enabled_stages(self) -> list[str]:
        return [name for name in STAGE_ORDER if getattr(self, name).enabled]

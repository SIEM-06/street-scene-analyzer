"""Pipeline stages. Importing this package registers the built-in stages."""

from street_scene.stages import anonymise, card, compose, count, enhance, ocr
from street_scene.stages.base import STAGE_REGISTRY, Stage, register_stage

__all__ = [
    "STAGE_REGISTRY",
    "Stage",
    "anonymise",
    "card",
    "compose",
    "count",
    "enhance",
    "ocr",
    "register_stage",
]

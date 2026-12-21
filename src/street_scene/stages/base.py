"""Stage interface and registry.

A stage is a class with a ``name`` and a ``run(ctx)`` method. Calling the stage times the
run and records it in ``ctx.timings_ms``. New stages register themselves with
``@register_stage`` and are switched on or off from the configuration.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar

from street_scene.types import SceneContext

if TYPE_CHECKING:
    from street_scene.config import PipelineConfig
    from street_scene.pipeline import Resources


class Stage(ABC):
    """Base class of every pipeline stage."""

    name: ClassVar[str]

    def __init__(self, config: PipelineConfig, resources: Resources) -> None:
        self.config = config
        self.resources = resources

    @abstractmethod
    def run(self, ctx: SceneContext) -> None:
        """Read from and write to the shared context."""

    def __call__(self, ctx: SceneContext) -> SceneContext:
        start = time.perf_counter()
        self.run(ctx)
        ctx.timings_ms[self.name] = round((time.perf_counter() - start) * 1000.0, 2)
        return ctx


STAGE_REGISTRY: dict[str, type[Stage]] = {}


def register_stage(cls: type[Stage]) -> type[Stage]:
    """Class decorator: make a stage available to the pipeline under ``cls.name``."""
    if cls.name in STAGE_REGISTRY:
        raise ValueError(f"stage '{cls.name}' is already registered")
    STAGE_REGISTRY[cls.name] = cls
    return cls

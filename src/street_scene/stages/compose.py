"""Stage 4: rough scene composition (heuristic, clearly labelled as such)."""

from __future__ import annotations

from street_scene.compose_heuristic import composition
from street_scene.stages.base import Stage, register_stage
from street_scene.types import SceneContext


@register_stage
class ComposeStage(Stage):
    name = "compose"

    def run(self, ctx: SceneContext) -> None:
        ctx.composition = composition(ctx.image, self.config.compose.work_width)

"""Demo service entry point: ``uvicorn app.main:app --port 8000``."""

import os
from pathlib import Path

from street_scene.api import create_app
from street_scene.config import PipelineConfig
from street_scene.pipeline import Pipeline

HERE = Path(__file__).parent

config = PipelineConfig()
if os.environ.get("STREET_SCENE_DETECTOR"):
    config = PipelineConfig.model_validate(
        {"models": {"detector": os.environ["STREET_SCENE_DETECTOR"]}}
    )

app = create_app(Pipeline(config), HERE / "static", HERE.parent / "samples")

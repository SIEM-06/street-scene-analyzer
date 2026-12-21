"""Demo service entry point: ``uvicorn app.main:app --port 8000``."""

from pathlib import Path

from street_scene.api import create_app

app = create_app(static_dir=Path(__file__).parent / "static")

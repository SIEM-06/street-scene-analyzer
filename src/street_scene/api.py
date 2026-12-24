"""FastAPI service: ``/health``, ``/analyze`` and a few sample photos to try it with.

Privacy design of ``/analyze``:

* The image is sent as the raw request body (``Content-Type: image/jpeg`` or similar),
  not as a multipart form. Multipart parsers spool large files to a temporary file on
  disk; reading the raw body keeps the original bytes in memory only.
* The body is size-limited while it streams in, decoded from memory, anonymised, and only
  the anonymised result is encoded for the response. The original is never written to
  disk and never returned.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse

from street_scene import __version__
from street_scene.config import PipelineConfig
from street_scene.labels import COLOURS, plural
from street_scene.models import MODELS, ModelMissingError, models_dir, required_models
from street_scene.ocr_engine import tesseract_available
from street_scene.pipeline import Pipeline, encode_jpeg
from street_scene.stages.card import PRIVACY_NOTE

DEFAULT_MAX_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 40_000_000
THUMB_WIDTH = 168


def create_app(
    pipeline: Pipeline | None = None,
    static_dir: Path | None = None,
    samples_dir: Path | None = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> FastAPI:
    """Build the application. Pass a pipeline to inject stub detectors in tests."""
    app = FastAPI(
        title="street-scene-analyzer",
        version=__version__,
        description="Anonymise a street photo first, then return counts, composition and "
        "sign text. " + PRIVACY_NOTE,
    )
    default_pipeline = pipeline or Pipeline(PipelineConfig())
    strict_config = default_pipeline.config.model_copy(deep=True)
    strict_config.anonymise.strict = True
    strict_pipeline = Pipeline(strict_config)
    strict_pipeline.resources = default_pipeline.resources  # share the loaded models
    for stage in strict_pipeline.stages:
        stage.resources = default_pipeline.resources

    @app.get("/health")
    def health() -> dict:
        cfg = default_pipeline.config.models
        directory = models_dir(cfg.dir)
        return {
            "status": "ok",
            "version": __version__,
            "stages": default_pipeline.stage_names,
            "models_present": {
                key: (directory / MODELS[key].filename).is_file()
                for key in required_models(cfg.detector)
            },
            "ocr_available": tesseract_available(default_pipeline.config.ocr.languages),
            "privacy_note": PRIVACY_NOTE,
        }

    @app.get("/labels")
    def labels() -> dict[str, dict[str, str]]:
        """Every object label with its plural and the colour the page draws it in."""
        return {k: {"plural": plural(k), "colour": colour} for k, colour in COLOURS.items()}

    @app.post("/analyze")
    async def analyze(
        request: Request,
        strict: bool = Query(False, description="redact whole uncertain persons"),
        annotated: bool = Query(True, description="also return the image with boxes drawn"),
    ) -> JSONResponse:
        chunks: list[bytes] = []
        received = 0
        async for chunk in request.stream():
            received += len(chunk)
            if received > max_bytes:
                raise HTTPException(413, f"image larger than {max_bytes} bytes")
            chunks.append(chunk)
        data = b"".join(chunks)
        if not data:
            raise HTTPException(400, "empty body: send the image bytes as the request body")
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        del data, chunks
        if image is None:
            raise HTTPException(400, "could not decode the body as an image")
        if image.shape[0] * image.shape[1] > MAX_PIXELS:
            raise HTTPException(413, "image has too many pixels")
        return await respond(image, "upload", strict, annotated)

    async def respond(image: np.ndarray, name: str, strict: bool, annotated: bool) -> JSONResponse:
        chosen = strict_pipeline if strict else default_pipeline
        try:
            ctx = await run_in_threadpool(chosen.run, image, name)
        except ModelMissingError as error:
            raise HTTPException(503, str(error)) from error
        finally:
            del image
        if not ctx.anonymised:
            raise HTTPException(500, "anonymisation did not run; refusing to return an image")
        quality = chosen.config.card.jpeg_quality
        payload = {
            "card": ctx.card,
            "image_jpeg_base64": base64.b64encode(encode_jpeg(ctx.image, quality)).decode("ascii"),
        }
        if annotated and ctx.annotated is not None:
            payload["annotated_jpeg_base64"] = base64.b64encode(
                encode_jpeg(ctx.annotated, quality)
            ).decode("ascii")
        return JSONResponse(payload)

    samples = _load_samples(samples_dir)

    @app.get("/samples")
    def list_samples() -> list[dict]:
        """Sample photos as thumbnails, too small to read a plate or see a face."""
        return [{"name": path.stem, "credit": credit, "thumbnail_jpeg_base64": thumb}
                for path, credit, thumb in samples.values()]  # fmt: skip

    @app.post("/samples/{name}")
    async def analyze_sample(
        name: str, strict: bool = False, annotated: bool = True
    ) -> JSONResponse:
        """Same answer as ``/analyze``, for one of the sample photos."""
        if name not in samples:
            raise HTTPException(404, "no such sample photo")
        path = samples[name][0]
        return await respond(cv2.imread(str(path)), path.name, strict, annotated)

    if static_dir is not None and (static_dir / "index.html").is_file():

        @app.get("/", include_in_schema=False)
        def index() -> FileResponse:
            return FileResponse(static_dir / "index.html")

    return app


def _load_samples(directory: Path | None) -> dict[str, tuple[Path, str, str]]:
    """Sample photos listed in ``attribution.json``: path, credit line and thumbnail."""
    if directory is None or not (directory / "attribution.json").is_file():
        return {}
    out = {}
    for entry in json.loads((directory / "attribution.json").read_text(encoding="utf-8")):
        path = directory / Path(entry["file"]).name
        image = cv2.imread(str(path))
        if image is None:
            continue
        height = round(THUMB_WIDTH * image.shape[0] / image.shape[1])
        small = cv2.resize(image, (THUMB_WIDTH, height), interpolation=cv2.INTER_AREA)
        thumb = base64.b64encode(encode_jpeg(small, 80)).decode("ascii")
        out[path.stem] = (path, f"Photo: {entry['author']}, CC BY 2.0", thumb)
    return out

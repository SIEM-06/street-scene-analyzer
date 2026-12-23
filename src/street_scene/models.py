"""Registry of the external model files: where they come from, licence and checksum.

Models are downloaded by ``scripts/download_models.py`` (or ``street-scene models``) and
are never committed. Every download is verified against the SHA-256 recorded here.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelSpec:
    key: str
    filename: str
    url: str
    sha256: str
    size_bytes: int
    licence: str
    licence_url: str
    description: str


_YUNET_COMMIT = "3e238d4f3653cfcc0e17ec8f744146a845967a00"

MODELS: dict[str, ModelSpec] = {
    "face": ModelSpec(
        key="face",
        filename="yunet_n_dynamic.onnx",
        url=(
            "https://raw.githubusercontent.com/ShiqiYu/libfacedetection.train/"
            f"{_YUNET_COMMIT}/onnx/yunet_n_dynamic.onnx"
        ),
        sha256="104ee26c71d5c270ce79a6b3dced91c91013260d29a6bf18f9296c5b8c4c2b12",
        size_bytes=322906,
        licence="BSD-3-Clause",
        licence_url=(
            f"https://github.com/ShiqiYu/libfacedetection.train/blob/{_YUNET_COMMIT}/LICENSE"
        ),
        description="YuNet-n face detector, dynamic input shape (trained on WIDER FACE)",
    ),
    "objects": ModelSpec(
        key="objects",
        filename="yolox_l.onnx",
        url="https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_l.onnx",
        sha256="7860ae79de6c89a3c1eb72ae9a2756c0ccfbe04b7791bb5880afabd97855a411",
        size_bytes=216746733,
        licence="Apache-2.0",
        licence_url="https://github.com/Megvii-BaseDetection/YOLOX/blob/main/LICENSE",
        description="YOLOX-l object detector, 640x640, 80 COCO classes (default)",
    ),
    "objects_fast": ModelSpec(
        key="objects_fast",
        filename="yolox_s.onnx",
        url="https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx",
        sha256="c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
        size_bytes=35858002,
        licence="Apache-2.0",
        licence_url="https://github.com/Megvii-BaseDetection/YOLOX/blob/main/LICENSE",
        description="YOLOX-s object detector, 640x640, 80 COCO classes (optional, faster)",
    ),
}

DETECTOR_MODELS = {"accurate": "objects", "fast": "objects_fast"}


def required_models(detector: str = "accurate") -> tuple[str, ...]:
    """Registry keys needed to run the pipeline with this detector."""
    return ("face", DETECTOR_MODELS[detector])


class ModelMissingError(FileNotFoundError):
    """Raised when a model file is needed but has not been downloaded."""


def models_dir(configured: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the model directory: env var wins, then the configured path."""
    env = os.environ.get("STREET_SCENE_MODELS_DIR")
    return Path(env) if env else Path(configured or "models")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_path(key: str, directory: str | os.PathLike[str] | None = None) -> Path:
    """Path of a downloaded model; raises :class:`ModelMissingError` with the fix."""
    spec = MODELS[key]
    path = models_dir(directory) / spec.filename
    if not path.is_file():
        raise ModelMissingError(
            f"model '{key}' not found at {path}. Run: python scripts/download_models.py "
            f"(or: street-scene models) to fetch it from {spec.url}"
        )
    return path


def download_model(key: str, directory: str | os.PathLike[str] | None = None) -> Path:
    """Download one model if needed and verify its checksum. Returns the local path."""
    spec = MODELS[key]
    target_dir = models_dir(directory)
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / spec.filename
    if target.is_file() and sha256_of(target) == spec.sha256:
        return target
    partial = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(spec.url, timeout=120) as response, open(partial, "wb") as out:
        while chunk := response.read(1 << 20):
            out.write(chunk)
    actual = sha256_of(partial)
    if actual != spec.sha256:
        partial.unlink(missing_ok=True)
        raise RuntimeError(
            f"checksum mismatch for {spec.filename}: expected {spec.sha256}, got {actual}"
        )
    partial.replace(target)
    return target

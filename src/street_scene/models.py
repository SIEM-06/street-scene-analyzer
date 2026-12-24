"""Registry of the external model files: where they come from, licence and checksum.

The object detector is published as a PyTorch checkpoint. Instead of converting it (which
would need PyTorch on every machine) this package ships the ONNX *graph* without weights;
its tensors point at byte ranges inside the official checkpoint, which ONNX Runtime reads
in place as external data. ``scripts/export_dfine_graph.py`` produced the graphs.

Models are downloaded by ``scripts/download_models.py`` (or ``street-scene models``) and
are never committed. Every download is verified against the SHA-256 recorded here.
"""

from __future__ import annotations

import gzip
import hashlib
import os
import urllib.request
from dataclasses import dataclass
from importlib import resources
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
    graph: str | None = None  # packaged ONNX graph whose weights live in ``filename``

    @property
    def entry(self) -> str:
        """The file to open: the graph when there is one, else the download itself."""
        return self.graph or self.filename


_YUNET_COMMIT = "3e238d4f3653cfcc0e17ec8f744146a845967a00"
_DFINE_RELEASE = "https://github.com/Peterande/storage/releases/download/dfinev1.0"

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
        filename="dfine_l_obj365_e25.pth",
        url=f"{_DFINE_RELEASE}/dfine_l_obj365_e25.pth",
        sha256="af2ec45453ce9dfb3208f852ae199adfd8fe232c458016b4bcb27bced23a69db",
        size_bytes=128413144,
        licence="Apache-2.0",
        licence_url="https://github.com/Peterande/D-FINE/blob/master/LICENSE",
        description="D-FINE-L object detector, 640x640, 365 Objects365 classes (default)",
        graph="dfine_l_obj365_e25.onnx",
    ),
    "objects_fast": ModelSpec(
        key="objects_fast",
        filename="dfine_s_obj365.pth",
        url=f"{_DFINE_RELEASE}/dfine_s_obj365.pth",
        sha256="b96e35e5aef3dfe4853b76efa7ac8d02179fedcf60f6f3cfb0e69b29399b71a2",
        size_bytes=43301094,
        licence="Apache-2.0",
        licence_url="https://github.com/Peterande/D-FINE/blob/master/LICENSE",
        description="D-FINE-S object detector, 640x640, 365 Objects365 classes (optional, faster)",
        graph="dfine_s_obj365.onnx",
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


def _write_graph(spec: ModelSpec, directory: Path) -> None:
    """Put the packaged graph next to its weights (ONNX Runtime looks for them there)."""
    if spec.graph:
        packed = resources.files("street_scene") / "data" / f"{spec.graph}.gz"
        (directory / spec.graph).write_bytes(gzip.decompress(packed.read_bytes()))


def model_path(key: str, directory: str | os.PathLike[str] | None = None) -> Path:
    """The file to load for a model; raises :class:`ModelMissingError` with the fix."""
    spec = MODELS[key]
    folder = models_dir(directory)
    if not (folder / spec.filename).is_file() or not (folder / spec.entry).is_file():
        raise ModelMissingError(
            f"model '{key}' not found in {folder}. Run: python scripts/download_models.py "
            f"(or: street-scene models) to fetch it from {spec.url}"
        )
    return folder / spec.entry


def download_model(key: str, directory: str | os.PathLike[str] | None = None) -> Path:
    """Download one model if needed and verify its checksum. Returns the file to load."""
    spec = MODELS[key]
    target_dir = models_dir(directory)
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / spec.filename
    if not (target.is_file() and sha256_of(target) == spec.sha256):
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
    _write_graph(spec, target_dir)
    return target_dir / spec.entry

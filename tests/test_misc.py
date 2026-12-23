from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from street_scene import models
from street_scene.compose_heuristic import composition
from street_scene.config import PipelineConfig
from street_scene.detectors.base import nms
from street_scene.detectors.yolox import COCO_CLASSES, decode_yolox, letterbox
from street_scene.detectors.yunet import decode_yunet, tile_origins
from street_scene.ocr_engine import TesseractEngine, looks_like_text, select_lines
from street_scene.synth import make_street_scene, render_sign
from street_scene.types import Box, TextLine

ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------- config


def test_default_yaml_matches_code_defaults():
    from_file = PipelineConfig.from_yaml(ROOT / "configs" / "default.yaml")
    assert from_file == PipelineConfig()


def test_unknown_keys_are_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump({"anonymise": {"stict": True}}))
    with pytest.raises(ValidationError):
        PipelineConfig.from_yaml(path)
    with pytest.raises(ValidationError):
        PipelineConfig.model_validate({"anonymise": {"plates": "maybe"}})


def test_enabled_stages_follow_the_flags():
    cfg = PipelineConfig()
    cfg.ocr.enabled = False
    assert cfg.enabled_stages() == ["enhance", "anonymise", "count", "compose", "card"]


# ----------------------------------------------------------------------------- models


def test_model_registry_is_complete_and_github_hosted():
    assert set(models.MODELS) == {"face", "objects", "objects_fast"}
    assert models.required_models() == ("face", "objects")
    assert models.required_models("fast") == ("face", "objects_fast")
    for spec in models.MODELS.values():
        assert len(spec.sha256) == 64 and int(spec.sha256, 16) >= 0
        assert spec.url.startswith(("https://raw.githubusercontent.com/", "https://github.com/"))
        assert spec.licence in {"BSD-3-Clause", "Apache-2.0", "MIT"}
        assert spec.licence_url.startswith("https://github.com/")


def test_models_dir_env_override_and_sha(tmp_path, monkeypatch):
    monkeypatch.setenv("STREET_SCENE_MODELS_DIR", str(tmp_path))
    assert models.models_dir("ignored") == tmp_path
    with pytest.raises(models.ModelMissingError):
        models.model_path("face")
    file = tmp_path / "x.bin"
    file.write_bytes(b"abc")
    assert models.sha256_of(file) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_models_doc_lists_the_registered_checksums():
    text = (ROOT / "docs" / "MODELS.md").read_text(encoding="utf-8")
    for spec in models.MODELS.values():
        assert spec.sha256 in text and spec.url in text and spec.licence in text


# -------------------------------------------------------------------------- detectors


def test_nms_keeps_best_of_overlapping_boxes():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], np.float32)
    scores = np.array([0.6, 0.9, 0.5], np.float32)
    assert nms(boxes, scores, 0.5) == [1, 2]
    assert nms(np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), 0.5) == []


def test_letterbox_keeps_aspect_and_pads():
    canvas, ratio = letterbox(np.zeros((100, 200, 3), np.uint8), 640)
    assert canvas.shape == (640, 640, 3) and ratio == pytest.approx(3.2)
    assert canvas[0, 0].tolist() == [0, 0, 0] and canvas[-1, -1].tolist() == [114, 114, 114]


def test_decode_yolox_grid_and_classes():
    raw = np.zeros((8400, 85), np.float32)
    out = decode_yolox(raw, 640)
    assert out.shape == (8400, 85)
    assert out[0, :4].tolist() == [0, 0, 8, 8]  # first cell of the stride-8 grid
    assert out[1, 0] == 8 and out[6400, 2] == 16  # next cell; first stride-16 cell
    assert len(COCO_CLASSES) == 80 and COCO_CLASSES[0] == "person"


def test_decode_yunet_single_hit():
    height = width = 64
    sizes = [(height // s) * (width // s) for s in (8, 16, 32)]
    cls = [np.zeros((1, n, 1), np.float32) for n in sizes]
    obj = [np.zeros((1, n, 1), np.float32) for n in sizes]
    box = [np.zeros((1, n, 4), np.float32) for n in sizes]
    kps = [np.zeros((1, n, 10), np.float32) for n in sizes]
    cls[1][0, 5, 0], obj[1][0, 5, 0] = 0.81, 1.0  # stride 16, row 1, col 1
    boxes, scores = decode_yunet([*cls, *obj, *box, *kps], height, width, 0.5)
    assert scores.tolist() == [pytest.approx(0.9)]
    assert boxes[0].tolist() == [8.0, 8.0, 24.0, 24.0]  # centre (16, 16), size 16


def test_tile_origins_cover_the_whole_length():
    assert tile_origins(500, 640, 0.25) == [0]
    origins = tile_origins(1500, 640, 0.25)
    assert origins[0] == 0 and origins[-1] == 1500 - 640
    covered = np.zeros(1500, bool)
    for origin in origins:
        covered[origin : origin + 640] = True
    assert covered.all()


@pytest.mark.models
def test_real_detectors_run_on_a_sample():
    import cv2

    from street_scene.detectors.yolox import YoloxDetector
    from street_scene.detectors.yunet import YuNetFaceDetector

    image = cv2.imread(str(ROOT / "samples" / "avenue_traffic.jpg"))
    objects = YoloxDetector(models.model_path("objects")).detect(image, 0.4)
    assert sum(d.label == "car" for d in objects) >= 3
    faces = YuNetFaceDetector(models.model_path("face")).detect(image, 0.6)
    assert faces == []  # the sample photos contain no identifiable people


# ------------------------------------------------------------------------ composition


def test_composition_on_synthetic_scenes_is_roughly_right():
    errors = []
    for seed in range(10):
        scene = make_street_scene(np.random.default_rng(seed), n_people=0, n_cars=0)
        result = composition(scene.image)
        assert result["sky_fraction"] + result["vegetation_fraction"] + result[
            "other_fraction"
        ] == pytest.approx(1.0, abs=1e-3)
        errors.append(abs(result["sky_fraction"] - scene.sky.mean()))
        errors.append(abs(result["vegetation_fraction"] - scene.vegetation.mean()))
    assert np.mean(errors) < 0.05
    assert "heuristic" in result["method"]


def test_composition_of_a_grey_wall_is_neither_sky_nor_green():
    result = composition(np.full((200, 300, 3), 90, np.uint8))
    assert result["sky_fraction"] == 0 and result["vegetation_fraction"] == 0


# ------------------------------------------------------------------------- synthetic


def test_synthetic_generators_are_deterministic():
    a = render_sign("ÇIKIŞ", np.random.default_rng(3), "hard")
    b = render_sign("ÇIKIŞ", np.random.default_rng(3), "hard")
    assert a.shape == (360, 640, 3) and np.array_equal(a, b)
    s1 = make_street_scene(np.random.default_rng(3))
    s2 = make_street_scene(np.random.default_rng(3))
    assert np.array_equal(s1.image, s2.image) and s1.faces == s2.faces
    assert len(s1.faces) == len(s1.persons) == 2 and len(s1.plates) == 2
    with pytest.raises(ValueError):
        render_sign("x", np.random.default_rng(0), "extreme")


# ------------------------------------------------------------------------------- OCR


def test_noise_filter_and_overlap_suppression():
    assert looks_like_text("ÇIKIŞ") and looks_like_text("D 100")
    assert not looks_like_text("|") and not looks_like_text("= >") and not looks_like_text("ab")
    lines = [
        TextLine("GİRİŞ", Box(0, 0, 100, 20), 90.0),
        TextLine("GIRIS", Box(2, 1, 99, 21), 70.0),  # same place, weaker reading
        TextLine("DURAK", Box(0, 50, 100, 70), 40.0),  # below the confidence floor
        TextLine("OTOPARK", Box(0, 100, 100, 120), 80.0),
    ]
    assert [line.text for line in select_lines(lines, 55.0)] == ["GİRİŞ", "OTOPARK"]


@pytest.mark.tesseract
def test_tesseract_reads_a_clean_turkish_sign():
    image = render_sign("ÇIKIŞ", np.random.default_rng(0), "clean")
    texts = [line.text for line in TesseractEngine().read(image)]
    assert "ÇIKIŞ" in texts


def test_readme_results_table_is_the_generated_one():
    """The README may only quote the table rendered from the JSON files in reports/."""
    root = Path(__file__).resolve().parents[1]
    results = root / "reports" / "RESULTS.md"
    if not results.is_file():
        pytest.skip("reports/RESULTS.md not generated")
    readme = (root / "README.md").read_text(encoding="utf-8")
    start, end = "<!-- results:start -->", "<!-- results:end -->"
    block = readme.split(start, 1)[1].split(end, 1)[0].strip()
    table = results.read_text(encoding="utf-8").split("\n\n", 2)[2].strip()
    assert block == table

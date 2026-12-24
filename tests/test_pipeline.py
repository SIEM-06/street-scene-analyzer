from __future__ import annotations

import json

import numpy as np
import pytest

from street_scene.config import STAGE_ORDER, CountConfig, PipelineConfig
from street_scene.models import ModelMissingError
from street_scene.pipeline import Pipeline, encode_jpeg, list_images
from street_scene.stages import STAGE_REGISTRY, Stage, register_stage
from street_scene.stages.count import countable
from street_scene.types import Box, Detection, TextLine
from tests.conftest import StubObjectDetector, StubOcr


def test_registry_has_every_stage_in_order():
    assert tuple(STAGE_REGISTRY) and set(STAGE_REGISTRY) == set(STAGE_ORDER)
    for name, cls in STAGE_REGISTRY.items():
        assert issubclass(cls, Stage) and cls.name == name


def test_registering_a_duplicate_stage_fails():
    with pytest.raises(ValueError):

        @register_stage
        class Again(Stage):  # pragma: no cover - never instantiated
            name = "enhance"

            def run(self, ctx):
                pass


def test_full_run_produces_a_complete_card(scene, stub_pipeline):
    pipeline = stub_pipeline()
    assert pipeline.stage_names == list(STAGE_ORDER)
    ctx = pipeline.run(scene.image, "scene.png")
    card = ctx.card
    assert json.loads(json.dumps(card)) == card  # JSON-serialisable
    assert card["schema_version"] == "1.2" and card["source"] == "scene.png"
    assert card["image"] == {"width": 640, "height": 480}
    assert card["privacy"]["anonymised"] is True
    assert card["privacy"]["mode"] == "default"
    assert card["privacy"]["redactions"]["face"] == len(scene.faces)
    assert 0 < card["privacy"]["redacted_area_fraction"] < 0.5
    assert "not a legal anonymisation guarantee" in card["privacy"]["note"]
    assert card["counts"] == {"person": len(scene.persons), "car": len(scene.vehicles)}
    assert len(card["objects"]) == len(scene.persons) + len(scene.vehicles)
    assert set(card["composition"]) == {
        "method", "sky_fraction", "vegetation_fraction", "other_fraction",
    }  # fmt: skip
    assert card["signs"] == [
        {"text": "İSTİKLAL CADDESİ", "confidence": 91.0, "box": [10, 10, 200, 40]}
    ]
    assert set(card["timings_ms"]) == {*STAGE_ORDER, "total"}
    assert card["timings_ms"]["total"] == pytest.approx(
        sum(v for k, v in card["timings_ms"].items() if k != "total"), abs=0.1
    )
    assert ctx.annotated is not None and ctx.annotated.shape == scene.image.shape


def test_stages_can_be_switched_off(scene, stub_pipeline):
    cfg = PipelineConfig()
    cfg.enhance.enabled = cfg.ocr.enabled = cfg.compose.enabled = False
    pipeline = stub_pipeline(cfg)
    assert pipeline.stage_names == ["anonymise", "count", "card"]
    ctx = pipeline.run(scene.image)
    assert set(ctx.timings_ms) == {"anonymise", "count", "card"}
    assert ctx.card["signs"] == [] and ctx.card["composition"] == {}


def test_strict_mode_is_recorded_and_redacts_more(scene, stub_pipeline):
    from tests.conftest import StubFaceDetector

    cfg = PipelineConfig()
    cfg.anonymise.strict = True
    no_faces = StubFaceDetector([])
    strict = stub_pipeline(cfg, face_detector=no_faces).run(scene.image)
    default = stub_pipeline(face_detector=StubFaceDetector([])).run(scene.image)
    assert strict.card["privacy"]["mode"] == "strict"
    assert strict.card["privacy"]["redactions"]["person_strict"] == len(scene.persons)
    assert default.card["privacy"]["redactions"]["head_fallback"] == len(scene.persons)
    assert (
        strict.card["privacy"]["redacted_area_fraction"]
        > default.card["privacy"]["redacted_area_fraction"]
    )


def test_object_detector_runs_once_and_count_reuses_it(scene, stub_pipeline):
    from tests.conftest import scene_detections

    detector = StubObjectDetector(scene_detections(scene))
    stub_pipeline(object_detector=detector).run(scene.image)
    assert detector.calls == 1


def test_each_class_has_its_own_threshold():
    box = Box(0, 0, 1, 1)
    detections = [
        Detection(box, "person", 0.55),
        Detection(box, "car", 0.55),
        Detection(box, "car", 0.65),
        Detection(box, "zebra", 0.99),
        Detection(box, "flag", 0.55),
    ]
    cfg = CountConfig()
    assert [(d.label, d.score) for d in countable(detections, cfg)] == [
        ("person", 0.55),
        ("car", 0.65),
        ("flag", 0.55),  # not tuned: falls back to the general threshold
    ]
    assert cfg.lowest_threshold == min(cfg.class_scores.values())
    cfg.classes = ["car"]
    assert len(countable(detections, cfg)) == 1


def test_card_shows_a_range_that_contains_each_count(scene, stub_pipeline):
    card = stub_pipeline().run(scene.image).card
    assert set(card["count_ranges"]) == {"person", "car"}
    for label, (low, high) in card["count_ranges"].items():
        assert 0 <= low <= card["counts"][label] <= high


def test_no_range_is_claimed_for_a_changed_threshold(scene, stub_pipeline):
    cfg = PipelineConfig()
    cfg.count.class_scores["person"] = 0.55
    card = stub_pipeline(cfg).run(scene.image).card
    assert "person" in card["counts"] and "person" not in card["count_ranges"]


def test_text_inside_vehicles_is_never_reported(scene, stub_pipeline):
    car = scene.vehicles[0]
    cx, cy = car.center
    on_car = TextLine("34 ABC 123", Box(cx - 20, cy - 5, cx + 20, cy + 5), 95.0)
    elsewhere = TextLine("DURAK", Box(2, 2, 40, 14), 90.0)
    ctx = stub_pipeline(ocr_engine=StubOcr([on_car, elsewhere])).run(scene.image)
    assert [s["text"] for s in ctx.card["signs"]] == ["DURAK"]


def test_post_correction_modes(scene, stub_pipeline):
    raw = TextLine("ISTIKLAL CADDFSI", Box(10, 10, 200, 40), 91.0)
    results = {}
    for mode in ("off", "skeleton", "skeleton+fuzzy"):
        cfg = PipelineConfig()
        cfg.ocr.post_correct = mode
        sign = stub_pipeline(cfg, ocr_engine=StubOcr([raw])).run(scene.image).card["signs"][0]
        results[mode] = (sign["text"], sign.get("raw_text"))
    assert results == {
        "off": ("ISTIKLAL CADDFSI", None),
        "skeleton": ("İSTİKLAL CADDFSI", "ISTIKLAL CADDFSI"),
        "skeleton+fuzzy": ("İSTİKLAL CADDESİ", "ISTIKLAL CADDFSI"),
    }


def test_invalid_inputs_are_rejected(stub_pipeline):
    pipeline = stub_pipeline()
    with pytest.raises(ValueError):
        pipeline.run(np.zeros((10, 10), np.uint8))
    with pytest.raises(ValueError):
        pipeline.run(np.zeros((10, 10, 3), np.float32))
    with pytest.raises(ValueError):
        pipeline.run_bytes(b"this is not an image")


def test_run_bytes_roundtrip(scene, stub_pipeline):
    ctx = stub_pipeline().run_bytes(encode_jpeg(scene.image), "upload")
    assert ctx.card["source"] == "upload" and ctx.anonymised


def test_missing_models_raise_a_helpful_error(scene, tmp_path, monkeypatch):
    monkeypatch.setenv("STREET_SCENE_MODELS_DIR", str(tmp_path))
    with pytest.raises(ModelMissingError, match="download_models"):
        Pipeline().run(scene.image)


def test_list_images(tmp_path):
    (tmp_path / "b.JPG").write_bytes(b"x")
    (tmp_path / "a.png").write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("x")
    assert [p.name for p in list_images(tmp_path)] == ["a.png", "b.JPG"]
    assert list_images(tmp_path / "a.png") == [tmp_path / "a.png"]
    with pytest.raises(FileNotFoundError):
        list_images(tmp_path / "missing")

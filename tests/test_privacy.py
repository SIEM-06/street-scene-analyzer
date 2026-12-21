"""The privacy properties the project stands on.

1. Obfuscation actually destroys the detail inside every selected region, and touches
   nothing outside.
2. The redaction plan covers faces, heads, people (strict) and plates as configured.
3. Nothing that reaches the disk contains the original detail of a redacted region.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from street_scene.config import AnonymiseConfig, PipelineConfig
from street_scene.metrics import boxes_to_mask, coverage
from street_scene.pipeline import Pipeline, PrivacyError, write_outputs
from street_scene.redact import FILL_COLOUR, head_band, lower_band, obfuscate, plate_candidates
from street_scene.stages.anonymise import plan_redactions
from street_scene.types import Box, Detection, SceneContext
from tests.conftest import StubFaceDetector, StubObjectDetector, StubOcr


def _detail(region: np.ndarray) -> float:
    """High-frequency energy: variance of the Laplacian."""
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY).astype(np.float64)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _random_boxes(rng: np.random.Generator, width: int, height: int, n: int) -> list[Box]:
    boxes = []
    for _ in range(n):
        w, h = rng.integers(12, width // 2), rng.integers(12, height // 2)
        x, y = rng.integers(-10, width - 4), rng.integers(-10, height - 4)  # may leave the frame
        boxes.append(Box(float(x), float(y), float(x + w), float(y + h)))
    return boxes


@pytest.mark.parametrize("seed", range(25))
@pytest.mark.parametrize("method", ["blur", "fill"])
def test_obfuscation_property(seed, method):
    """For random textured images and random boxes (including out-of-frame ones)."""
    rng = np.random.default_rng(seed)
    width, height = int(rng.integers(80, 320)), int(rng.integers(80, 240))
    image = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    boxes = _random_boxes(rng, width, height, int(rng.integers(1, 5)))
    original = image.copy()

    out = obfuscate(image, boxes, method)

    assert np.array_equal(image, original), "the input array must not be modified"
    mask = boxes_to_mask(boxes, width, height)
    assert np.array_equal(out[~mask], original[~mask]), "pixels outside the boxes changed"
    for box in boxes:
        x1, y1, x2, y2 = box.clip(width, height).to_int()
        if x2 <= x1 or y2 <= y1:
            continue
        before, after = original[y1:y2, x1:x2], out[y1:y2, x1:x2]
        changed = np.mean(np.any(before != after, axis=2))
        assert changed > 0.95, "almost every pixel inside a region must be altered"
        if method == "fill":
            assert np.all(after == np.array(FILL_COLOUR, np.uint8))
        elif min(x2 - x1, y2 - y1) >= 8:
            assert _detail(after) < 0.02 * _detail(before), "fine detail survived the blur"


def test_blur_output_does_not_depend_on_fine_detail():
    """Two regions with the same coarse content but different fine detail blur alike."""
    rng = np.random.default_rng(1)
    base = np.full((64, 64, 3), 120, np.uint8)
    a = np.clip(base + rng.integers(-40, 41, base.shape), 0, 255).astype(np.uint8)
    b = np.clip(base + rng.integers(-40, 41, base.shape), 0, 255).astype(np.uint8)
    box = [Box(0, 0, 64, 64)]
    diff_before = np.abs(a.astype(int) - b.astype(int)).mean()
    diff_after = np.abs(obfuscate(a, box).astype(int) - obfuscate(b, box).astype(int)).mean()
    assert diff_after < 0.1 * diff_before


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError):
        obfuscate(np.zeros((10, 10, 3), np.uint8), [Box(0, 0, 5, 5)], "sharpen")


def test_band_helpers():
    box = Box(100, 100, 200, 300)
    assert head_band(box, 0.25) == Box(100, 100, 200, 150)
    assert lower_band(box, 0.4) == Box(100, 180, 200, 300)
    assert lower_band(box) == Box(100, 170, 200, 300)


def test_plate_candidates_find_a_drawn_plate():
    image = np.full((240, 320, 3), (140, 60, 30), np.uint8)  # car-coloured crop
    cv2.rectangle(image, (110, 150), (210, 176), (235, 235, 235), -1)
    cv2.putText(image, "34 AB 123", (114, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (10, 10, 10), 2)
    plate = Box(110, 150, 210, 176)
    candidates = plate_candidates(image, Box(0, 0, 320, 240))
    assert candidates, "no candidate found"
    mask = boxes_to_mask([c.expand(0.25) for c in candidates], 320, 240)
    assert coverage(plate, mask) > 0.8


def test_plate_candidates_on_blank_vehicle_is_empty():
    image = np.full((200, 300, 3), 90, np.uint8)
    assert plate_candidates(image, Box(0, 0, 300, 200)) == []
    assert plate_candidates(image, Box(0, 0, 10, 10)) == []  # too small to search


# ------------------------------------------------------------------ redaction planning

PERSON = Detection(Box(100, 100, 160, 300), "person", 0.9)
CAR = Detection(Box(300, 200, 500, 320), "car", 0.9)
IMAGE = np.full((400, 600, 3), 128, np.uint8)


def _kinds(plan):
    return sorted(r.kind for r in plan)


def test_detected_face_is_redacted_with_margin():
    face = Detection(Box(120, 105, 140, 130), "face", 0.8)
    plan = plan_redactions(IMAGE, [face], [PERSON], AnonymiseConfig(plates="off"))
    assert _kinds(plan) == ["face"]
    assert plan[0].box == face.box.expand(0.25)


def test_person_without_face_gets_head_fallback():
    plan = plan_redactions(IMAGE, [], [PERSON], AnonymiseConfig(plates="off"))
    assert _kinds(plan) == ["head_fallback"]
    assert plan[0].box == Box(100, 100, 160, 100 + 0.22 * 200)
    off = AnonymiseConfig(plates="off", head_fallback=False)
    assert plan_redactions(IMAGE, [], [PERSON], off) == []


def test_strict_redacts_whole_person_unless_face_is_certain():
    cfg = AnonymiseConfig(plates="off", strict=True)
    weak = Detection(Box(120, 105, 140, 130), "face", 0.4)
    strong = Detection(Box(120, 105, 140, 130), "face", 0.9)
    assert "person_strict" in _kinds(plan_redactions(IMAGE, [], [PERSON], cfg))
    assert "person_strict" in _kinds(plan_redactions(IMAGE, [weak], [PERSON], cfg))
    assert _kinds(plan_redactions(IMAGE, [strong], [PERSON], cfg)) == ["face"]


def test_low_score_person_is_ignored():
    faint = Detection(PERSON.box, "person", 0.1)
    assert plan_redactions(IMAGE, [], [faint], AnonymiseConfig(plates="off")) == []


@pytest.mark.parametrize(
    ("mode", "strict", "expected"),
    [
        ("off", False, []),
        ("band", False, ["plate_band"]),
        ("heuristic", False, []),  # blank car: the heuristic finds nothing
        ("heuristic+band", False, ["plate_band"]),  # ... so the band takes over
        ("heuristic", True, ["plate_band"]),  # strict always adds the band
        ("off", True, []),  # an explicit "off" is respected even in strict mode
    ],
)
def test_plate_modes_on_a_vehicle_without_visible_plate(mode, strict, expected):
    cfg = AnonymiseConfig(plates=mode, strict=strict, head_fallback=False)
    plan = plan_redactions(IMAGE, [], [CAR], cfg)
    assert _kinds(plan) == expected
    if expected:
        assert plan[0].box == lower_band(CAR.box, 0.35)


# ------------------------------------------------------------- what reaches the disk


def test_pipeline_redacts_every_ground_truth_region(scene, stub_pipeline):
    original = scene.image.copy()
    ctx = stub_pipeline().run(scene.image)
    assert np.array_equal(scene.image, original), "the caller's array must stay intact"
    assert ctx.anonymised
    for box in scene.faces + scene.plates:
        x1, y1, x2, y2 = box.to_int()
        assert _detail(ctx.image[y1:y2, x1:x2]) < 0.05 * _detail(original[y1:y2, x1:x2])
        if ctx.annotated is not None:
            inner = Box(x1 + 3, y1 + 3, x2 - 3, y2 - 3).to_int()  # skip drawn box outlines
            ix1, iy1, ix2, iy2 = inner
            if ix2 - ix1 >= 6 and iy2 - iy1 >= 6:
                assert _detail(ctx.annotated[iy1:iy2, ix1:ix2]) < 0.2 * _detail(
                    original[iy1:iy2, ix1:ix2]
                )


def test_later_stages_only_see_redacted_pixels(scene, stub_pipeline):
    ocr = StubOcr()
    ctx = stub_pipeline(ocr_engine=ocr).run(scene.image)
    assert len(ocr.seen) == 1
    assert np.array_equal(ocr.seen[0], ctx.image)
    x1, y1, x2, y2 = scene.faces[0].to_int()
    assert not np.array_equal(ocr.seen[0][y1:y2, x1:x2], scene.image[y1:y2, x1:x2])


def test_no_unredacted_copy_reaches_the_disk(scene, stub_pipeline, tmp_path, monkeypatch):
    """Scan every file written anywhere we can write: output dir and temp dir."""
    out_dir, temp_dir = tmp_path / "out", tmp_path / "tmp"
    temp_dir.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp_dir))
    monkeypatch.setenv("TMPDIR", str(temp_dir))
    original = scene.image.copy()
    source_bytes = cv2.imencode(".png", original)[1].tobytes()

    ctx = stub_pipeline().run(scene.image, "scene.png")
    written = write_outputs(ctx, out_dir)

    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert {p.name for p in files} == {
        "scene.anonymised.jpg",
        "scene.annotated.jpg",
        "scene.card.json",
    }
    assert set(written) == {"anonymised", "annotated", "card"}
    images = 0
    for path in files:
        data = path.read_bytes()
        assert data != source_bytes
        decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if decoded is None:
            continue
        images += 1
        assert decoded.shape == original.shape
        for box in scene.faces + scene.plates:
            x1, y1, x2, y2 = Box(box.x1 + 3, box.y1 + 3, box.x2 - 3, box.y2 - 3).to_int()
            if x2 - x1 < 6 or y2 - y1 < 6:
                continue
            assert _detail(decoded[y1:y2, x1:x2]) < 0.2 * _detail(original[y1:y2, x1:x2]), (
                f"{path.name} still contains the detail of a redacted region"
            )
    assert images == 2
    assert "pixels" not in (out_dir / "scene.card.json").read_text(encoding="utf-8")


def test_pipeline_refuses_to_run_without_anonymisation():
    cfg = PipelineConfig()
    cfg.anonymise.enabled = False
    with pytest.raises(PrivacyError):
        Pipeline(cfg)


def test_write_outputs_refuses_unanonymised_context(tmp_path, scene):
    cfg = PipelineConfig(allow_unanonymised_output=True)
    cfg.anonymise.enabled = False
    pipeline = Pipeline(
        cfg, object_detector=StubObjectDetector([]), ocr_engine=StubOcr(),
        face_detector=StubFaceDetector([]),
    )  # fmt: skip
    ctx = pipeline.run(scene.image)
    assert ctx.anonymised is False and ctx.card["privacy"]["anonymised"] is False
    with pytest.raises(PrivacyError):
        write_outputs(ctx, tmp_path)
    assert list(Path(tmp_path).iterdir()) == []
    with pytest.raises(PrivacyError):
        write_outputs(SceneContext(image=scene.image), tmp_path)

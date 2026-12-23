from __future__ import annotations

import base64
import json
import tempfile

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from street_scene import cli
from street_scene.api import create_app
from street_scene.pipeline import encode_jpeg

runner = CliRunner()


@pytest.fixture
def image_dir(tmp_path, scene):
    directory = tmp_path / "in"
    directory.mkdir()
    for name in ("a.png", "b.png"):
        cv2.imwrite(str(directory / name), scene.image)
    return directory


@pytest.fixture
def patched_cli(monkeypatch, stub_pipeline):
    """Make the CLI build pipelines with stub detectors instead of ONNX models."""
    monkeypatch.setattr(cli, "Pipeline", lambda config: stub_pipeline(config))


def test_analyze_batch_writes_outputs_and_timings(patched_cli, image_dir, tmp_path):
    out = tmp_path / "out"
    result = runner.invoke(cli.app, ["analyze", str(image_dir), "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert {p.name for p in out.iterdir()} == {
        "a.anonymised.jpg", "a.annotated.jpg", "a.card.json",
        "b.anonymised.jpg", "b.annotated.jpg", "b.card.json",
    }  # fmt: skip
    assert "p95 ms" in result.output and "anonymise" in result.output
    card = json.loads((out / "a.card.json").read_text(encoding="utf-8"))
    assert card["privacy"]["anonymised"] is True and card["privacy"]["mode"] == "default"


def test_anonymize_only_runs_privacy_stages(patched_cli, image_dir, tmp_path):
    out = tmp_path / "out"
    result = runner.invoke(
        cli.app, ["anonymize", str(image_dir / "a.png"), "-o", str(out), "--strict"]
    )
    assert result.exit_code == 0, result.output
    card = json.loads((out / "a.card.json").read_text(encoding="utf-8"))
    assert set(card["timings_ms"]) == {"anonymise", "card", "total"}
    assert card["privacy"]["mode"] == "strict" and card["counts"] == {}
    assert not (out / "a.annotated.jpg").exists()


def test_fill_method_from_cli(patched_cli, image_dir, tmp_path, scene):
    out = tmp_path / "out"
    result = runner.invoke(
        cli.app, ["anonymize", str(image_dir / "a.png"), "-o", str(out), "--method", "fill"]
    )
    assert result.exit_code == 0, result.output
    image = cv2.imread(str(out / "a.anonymised.jpg"))
    x1, y1, x2, y2 = scene.faces[0].to_int()
    assert image[y1 + 2 : y2 - 2, x1 + 2 : x2 - 2].std() < 6  # flat fill (JPEG tolerance)


def test_benchmark_writes_report_and_no_images(patched_cli, image_dir, tmp_path):
    report = tmp_path / "latency.json"
    result = runner.invoke(
        cli.app, ["benchmark", str(image_dir), "--repeat", "2", "--report", str(report)]
    )
    assert result.exit_code == 0, result.output
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["images"] == 2 and data["repeat"] == 2
    assert {"anonymise", "count", "total"} <= set(data["stages"])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["in", "latency.json"]


def test_cli_errors(patched_cli, tmp_path, monkeypatch):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert runner.invoke(cli.app, ["analyze", str(empty)]).exit_code == 1
    assert runner.invoke(cli.app, ["version"]).output.strip() == "0.2.0"


def test_cli_reports_missing_models(image_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("STREET_SCENE_MODELS_DIR", str(tmp_path / "nowhere"))
    result = runner.invoke(cli.app, ["analyze", str(image_dir), "--out", str(tmp_path / "o")])
    assert result.exit_code == 2
    assert "download_models.py" in result.output
    assert not (tmp_path / "o").exists()


# -------------------------------------------------------------------------------- API


@pytest.fixture
def client(stub_pipeline):
    return TestClient(create_app(stub_pipeline(), max_bytes=2_000_000))


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["version"] == "0.2.0"
    assert body["stages"][:2] == ["enhance", "anonymise"]
    assert set(body["models_present"]) == {"face", "objects"}


def test_analyze_returns_only_anonymised_pixels(client, scene, tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    payload = cv2.imencode(".png", scene.image)[1].tobytes()
    response = client.post("/analyze", content=payload, headers={"Content-Type": "image/png"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["card"]["privacy"]["anonymised"] is True
    assert body["card"]["counts"]["person"] == len(scene.persons)
    for key in ("image_jpeg_base64", "annotated_jpeg_base64"):
        image = cv2.imdecode(np.frombuffer(base64.b64decode(body[key]), np.uint8), 1)
        assert image.shape == scene.image.shape
        x1, y1, x2, y2 = scene.faces[0].to_int()
        region = image[y1 + 3 : y2 - 3, x1 + 3 : x2 - 3]
        assert region.std() < 0.3 * scene.image[y1 + 3 : y2 - 3, x1 + 3 : x2 - 3].std()
    assert list(tmp_path.iterdir()) == [], "the request must not create any file"


def test_analyze_strict_and_plain_flags(client, scene):
    payload = encode_jpeg(scene.image)
    body = client.post("/analyze?strict=true&annotated=false", content=payload).json()
    assert body["card"]["privacy"]["mode"] == "strict"
    assert "annotated_jpeg_base64" not in body


def test_analyze_rejects_bad_input(client):
    assert client.post("/analyze", content=b"").status_code == 400
    assert client.post("/analyze", content=b"not an image").status_code == 400
    assert client.post("/analyze", content=b"x" * 2_000_001).status_code == 413


def test_missing_models_give_503(scene, tmp_path, monkeypatch):
    monkeypatch.setenv("STREET_SCENE_MODELS_DIR", str(tmp_path))
    response = TestClient(create_app()).post("/analyze", content=encode_jpeg(scene.image))
    assert response.status_code == 503 and "download_models.py" in response.json()["detail"]


def test_index_page_is_served(stub_pipeline):
    from pathlib import Path

    static = Path(__file__).resolve().parents[1] / "app" / "static"
    page = TestClient(create_app(stub_pipeline(), static_dir=static)).get("/")
    assert page.status_code == 200 and "not a legal anonymisation guarantee" in page.text


def test_samples_are_thumbnails_and_run_through_the_same_pipeline(stub_pipeline):
    from pathlib import Path

    samples = Path(__file__).resolve().parents[1] / "samples"
    client = TestClient(create_app(stub_pipeline(), samples_dir=samples))
    items = client.get("/samples").json()
    assert len(items) == len(list(samples.glob("*.jpg")))
    thumb = cv2.imdecode(
        np.frombuffer(base64.b64decode(items[0]["thumbnail_jpeg_base64"]), np.uint8), 1
    )
    assert thumb.shape[1] == 168 and "CC BY" in items[0]["credit"]
    body = client.post(f"/samples/{items[0]['name']}?annotated=false").json()
    assert body["card"]["privacy"]["anonymised"] is True and "annotated_jpeg_base64" not in body
    assert client.post("/samples/..%2Fpyproject").status_code == 404
    assert client.post("/samples/unknown").status_code == 404


def test_without_a_samples_folder_the_list_is_empty(client):
    assert client.get("/samples").json() == []

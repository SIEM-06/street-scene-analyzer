"""Command line interface: ``street-scene analyze | anonymize | benchmark | models``."""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Optional

import typer

from street_scene import __version__
from street_scene.config import STAGE_ORDER, PipelineConfig
from street_scene.models import (
    MODELS,
    ModelMissingError,
    download_model,
    models_dir,
    required_models,
)
from street_scene.pipeline import Pipeline, list_images, write_outputs

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Privacy-first street image analytics: anonymise first, then analyse.",
)


def _load_config(
    config_path: Optional[Path], strict: bool, method: Optional[str], fast: bool = False
) -> PipelineConfig:
    cfg = PipelineConfig.from_yaml(config_path) if config_path else PipelineConfig()
    if strict:
        cfg.anonymise.strict = True
    if fast:
        cfg.models.detector = "fast"
    if method:
        cfg.anonymise.method = method  # type: ignore[assignment]
        cfg = PipelineConfig.model_validate(cfg.model_dump())
    return cfg


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return ordered[index]


def _timing_summary(per_image: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    keys = [*(s for s in STAGE_ORDER if any(s in t for t in per_image)), "total"]
    for key in keys:
        values = [t[key] for t in per_image if key in t]
        summary[key] = {
            "mean_ms": round(statistics.fmean(values), 1),
            "p50_ms": round(_percentile(values, 0.5), 1),
            "p95_ms": round(_percentile(values, 0.95), 1),
        }
    return summary


def _print_timing(summary: dict[str, dict[str, float]]) -> None:
    typer.echo(f"{'stage':<12}{'mean ms':>10}{'p50 ms':>10}{'p95 ms':>10}")
    for stage, row in summary.items():
        typer.echo(
            f"{stage:<12}{row['mean_ms']:>10.1f}{row['p50_ms']:>10.1f}{row['p95_ms']:>10.1f}"
        )


def _run_batch(pipeline: Pipeline, source: Path, out: Path) -> list[dict[str, float]]:
    images = list_images(source)
    if not images:
        typer.echo(f"no images found in {source}", err=True)
        raise typer.Exit(code=1)
    try:
        pipeline.warm_up()
    except ModelMissingError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error
    timings: list[dict[str, float]] = []
    failures = 0
    for path in images:
        try:
            ctx = pipeline.run_file(path)
        except ValueError as error:
            failures += 1
            typer.echo(f"skipped {path.name}: {error}", err=True)
            continue
        written = write_outputs(ctx, out, pipeline.config.card.jpeg_quality)
        timing = {**ctx.timings_ms, "total": round(sum(ctx.timings_ms.values()), 2)}
        timings.append(timing)
        kinds = ", ".join(f"{k}={v}" for k, v in ctx.counts.items()) or "no counted objects"
        typer.echo(
            f"{path.name}: {len(ctx.redactions)} redactions; {kinds}; "
            f"{timing['total']:.0f} ms -> {written['anonymised']}"
        )
    if not timings:
        raise typer.Exit(code=1)
    if len(timings) > 1:
        typer.echo("")
        _print_timing(_timing_summary(timings))
    if failures:
        typer.echo(f"{failures} file(s) could not be read", err=True)
    return timings


@app.command()
def analyze(
    source: Path = typer.Argument(..., help="image file or directory of images"),
    out: Path = typer.Option(Path("out"), "--out", "-o", help="output directory"),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="YAML configuration"),
    strict: bool = typer.Option(False, "--strict", help="redact whole uncertain persons"),
    method: Optional[str] = typer.Option(None, "--method", help="blur or fill"),
    fast: bool = typer.Option(False, "--fast", help="small detector: quicker, counts less well"),
) -> None:
    """Anonymise, then count objects, estimate composition and read signs."""
    pipeline = Pipeline(_load_config(config, strict, method, fast))
    _run_batch(pipeline, source, out)


@app.command()
def anonymize(
    source: Path = typer.Argument(..., help="image file or directory of images"),
    out: Path = typer.Option(Path("out"), "--out", "-o", help="output directory"),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="YAML configuration"),
    strict: bool = typer.Option(False, "--strict", help="redact whole uncertain persons"),
    method: Optional[str] = typer.Option(None, "--method", help="blur or fill"),
    fast: bool = typer.Option(False, "--fast", help="small detector: quicker, counts less well"),
) -> None:
    """Only anonymise: faces, uncertain heads and licence plates."""
    cfg = _load_config(config, strict, method, fast)
    for name in ("enhance", "count", "compose", "ocr"):
        getattr(cfg, name).enabled = False
    cfg.card.draw_boxes = False
    _run_batch(Pipeline(cfg), source, out)


@app.command()
def benchmark(
    source: Path = typer.Argument(..., help="image file or directory of images"),
    repeat: int = typer.Option(3, "--repeat", "-r", min=1, help="passes over the images"),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="YAML configuration"),
    strict: bool = typer.Option(False, "--strict"),
    fast: bool = typer.Option(False, "--fast", help="small detector: quicker, counts less well"),
    report: Optional[Path] = typer.Option(None, "--report", help="write the summary as JSON"),
) -> None:
    """Per-stage latency over a set of images. Writes no images."""
    pipeline = Pipeline(_load_config(config, strict, None, fast))
    images = list_images(source)
    if not images:
        typer.echo(f"no images found in {source}", err=True)
        raise typer.Exit(code=1)
    try:
        start = time.perf_counter()
        pipeline.warm_up()
        load_ms = (time.perf_counter() - start) * 1000.0
    except ModelMissingError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error
    pipeline.run_file(images[0])  # warm-up run, not timed
    timings: list[dict[str, float]] = []
    megapixels: list[float] = []
    for _ in range(repeat):
        for path in images:
            ctx = pipeline.run_file(path)
            timings.append({**ctx.timings_ms, "total": round(sum(ctx.timings_ms.values()), 2)})
            megapixels.append(ctx.size[0] * ctx.size[1] / 1e6)
    summary = _timing_summary(timings)
    typer.echo(
        f"{len(images)} image(s) x {repeat} pass(es), mean {statistics.fmean(megapixels):.2f} MP; "
        f"model load {load_ms:.0f} ms"
    )
    _print_timing(summary)
    if report:
        report.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "images": len(images),
            "repeat": repeat,
            "mean_megapixels": round(statistics.fmean(megapixels), 3),
            "model_load_ms": round(load_ms, 1),
            "strict": strict,
            "stages": summary,
        }
        report.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        typer.echo(f"wrote {report}")


@app.command()
def models(
    directory: Optional[Path] = typer.Option(None, "--dir", help="target directory"),
    fast: bool = typer.Option(False, "--fast", help="small detector (36 MB) instead of YOLOX-l"),
) -> None:
    """Download the ONNX models and verify their SHA-256 checksums."""
    for key in required_models("fast" if fast else "accurate"):
        path = download_model(key, directory)
        typer.echo(f"{key}: {path} ({MODELS[key].licence}, sha256 ok)")
    typer.echo(f"models directory: {models_dir(directory)}")


CONFIG_HEADER = """\
# Default configuration of street-scene-analyzer (generated by: street-scene config).
# Every value below equals the built-in default; a test keeps the two in sync.
# Copy this file, change what you need, and pass it with --config.
# Stage order is fixed: enhance -> anonymise -> count -> compose -> ocr -> card.
"""


@app.command()
def config() -> None:
    """Print the default configuration as YAML."""
    import yaml

    body = yaml.safe_dump(PipelineConfig().model_dump(), sort_keys=False, allow_unicode=True)
    typer.echo(CONFIG_HEADER + body, nl=False)


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


if __name__ == "__main__":  # pragma: no cover
    app()

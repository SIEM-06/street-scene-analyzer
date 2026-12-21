# street-scene-analyzer

Privacy-first street image analytics: a street photo is anonymised first (faces, heads,
licence plates), and only then counted, described and read. The output is an anonymised,
annotated image and a JSON "scene card".

![Annotated, anonymised example](reports/figures/example_avenue_traffic.jpg)

*Photo: Daniel Oines, CC BY 2.0. The lower part of every detected vehicle is blurred before
anything else happens. See [ATTRIBUTION.md](ATTRIBUTION.md).*

## Try it in 30 seconds

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
sudo apt-get install -y tesseract-ocr tesseract-ocr-tur   # only needed for sign OCR
street-scene models                                       # downloads 2 ONNX files, checks SHA-256
street-scene analyze samples --out out                    # anonymised + annotated images, JSON cards
```

Other entry points:

```bash
street-scene anonymize photo.jpg --strict --out out   # redaction only; whole uncertain people are blurred
street-scene benchmark samples --repeat 3             # per-stage latency, writes no images
make serve                                            # FastAPI on http://127.0.0.1:8000 with an upload page
```

A real call against the running service (`make serve`), with the image fields left out:

```console
$ curl -s -X POST "http://127.0.0.1:8000/analyze?annotated=false" \
       -H "Content-Type: image/jpeg" --data-binary @samples/street_sign_hillside.jpg
{"card": {"privacy": {"anonymised": true, "mode": "default", "method": "blur",
    "redactions": {"face": 2}, "redacted_area_fraction": 0.0017,
    "note": "Blurring is best-effort and not a legal anonymisation guarantee."},
  "counts": {"traffic light": 2},
  "composition": {"method": "colour-position heuristic (not semantic segmentation)",
    "sky_fraction": 0.1314, "vegetation_fraction": 0.0215, "other_fraction": 0.8472},
  "signs": [{"text": "Laguna Ave", "confidence": 94.0, "box": [414, 253, 580, 290]}],
  "timings_ms": {"enhance": 58.03, "anonymise": 372.45, "count": 0.15, "compose": 4.58,
    "ocr": 1268.85, "card": 3.01, "total": 1707.07}, ...},
 "image_jpeg_base64": "..."}
```

That photo contains no people. The two "face" redactions are false alarms of a detector
that is deliberately run at a low threshold: for privacy, blurring a patch of tree is
cheaper than missing a face.

## What problem it solves

Street photos are useful (how busy is this junction, what does this sign say, how much
green is in view) and they are personal data, because they show faces and number plates.
Most analysis scripts read the raw photo and blur at the end, if at all. Here the order is
enforced by the code:

- redaction is stage 2 of 6, and every later stage only receives redacted pixels;
- the pipeline refuses to be built with anonymisation switched off, and the writer refuses
  a result that did not pass through it;
- an uploaded photo is decoded from memory and never written to disk; only redacted pixels
  are returned;
- faces are detected, never recognised: no identity features, no stored face crops.

## Architecture

```mermaid
flowchart LR
    IN[/"street photo"/] --> E["1 enhance<br/>only if a diagnostic fires"]
    E --> A["2 anonymise<br/>faces, heads, plate band"]
    A --> C["3 count<br/>objects per class"]
    C --> S["4 compose<br/>sky / vegetation heuristic"]
    S --> O["5 ocr<br/>signs, Turkish + English"]
    O --> K["6 card"]
    K --> IMG[/"anonymised image"/]
    K --> CARD[/"scene card (JSON)"/]
```

Every stage is a class with the same `run(ctx)` interface, is timed automatically and can
be switched off in YAML. Details, the reasons for the order and the anonymisation logic
are in [docs/architecture.md](docs/architecture.md).

| Stage | What it uses | Licence |
|---|---|---|
| enhance | OpenCV operations chosen by measured diagnostics (exposure, haze, noise, contrast, cast) | Apache-2.0 |
| anonymise | YuNet face detector, YOLOX-s person/vehicle boxes, blur or fill | BSD-3-Clause, Apache-2.0 |
| count | the YOLOX-s boxes already found in stage 2 | Apache-2.0 |
| compose | a colour/position heuristic, **not** semantic segmentation | MIT (this repo) |
| ocr | Tesseract 5 with `tur` + `eng` | Apache-2.0 |

No Ultralytics/YOLO code or weights are used (AGPL-3.0 would not fit an MIT repository).
Model sources and checksums: [docs/MODELS.md](docs/MODELS.md).

## Results

Every row is produced by a script in `scripts/` and read from a JSON file in `reports/`;
a test fails if this table differs from the generated one.

<!-- results:start -->
| What | Metric | Result | Evaluated on | Report |
|---|---|---|---|---|
| **Face anonymisation**, default mode | faces with ≥ 80% of the box redacted | **92.5%** | 816 faces, Open Images V7 val | [`anonymisation_eval.json`](reports/anonymisation_eval.json) |
| … `--strict` | same | 95.7% (redacts 27.3% of the image vs 15.1%) | same | [`anonymisation_eval.json`](reports/anonymisation_eval.json) |
| … detector at its stock threshold (0.9), one pass | same | 52.0% | same | [`anonymisation_eval.json`](reports/anonymisation_eval.json) |
| … street-context images only, default mode | same | 92.3% | 570 faces | [`anonymisation_eval.json`](reports/anonymisation_eval.json) |
| … faces under 24 px tall, default mode | same | 77.3% | only 44 faces: weak evidence | [`anonymisation_eval.json`](reports/anonymisation_eval.json) |
| … small faces on WIDER FACE | same | **pending** | dataset host blocked; `notebooks/colab_benchmarks.ipynb` | not yet |
| **Plate anonymisation**, vehicle band (default) | plates with ≥ 80% of the box redacted | **95.2%** (redacts 41.2% of these close-up images) | 412 plates, Open Images V7 val | [`anonymisation_eval.json`](reports/anonymisation_eval.json) |
| … classical plate detector only | same | 33.7% (redacts 7.3%) | same | [`anonymisation_eval.json`](reports/anonymisation_eval.json) |
| **Counting**, YOLOX-s at the dev-chosen threshold 0.25 | exact count per image and class | **36.3%** (±1: 76.5%, MAE 1.10) | 150 COCO val2017 street images (test half) | [`counting_eval.json`](reports/counting_eval.json) |
| … people, by how many are in the frame | exact count | 1-3: 69%, 4-9: 23%, 10+: 0% | same | [`counting_eval.json`](reports/counting_eval.json) |
| **Enhancement**, haze | SSIM before → after | 0.698 → 0.926 (always-on: 0.768) | 40 held-out COCO val2017 photos, synthetic damage | [`enhancement_eval.json`](reports/enhancement_eval.json) |
| … low light | same | 0.563 → 0.824 (always-on: 0.786) | same | [`enhancement_eval.json`](reports/enhancement_eval.json) |
| … noise (σ = 15) | same | 0.714 → 0.816 (always-on: 0.640) | same | [`enhancement_eval.json`](reports/enhancement_eval.json) |
| … undamaged photos | photos left bit-identical | 32 of 40 (always-on SSIM: 0.772) | same | [`enhancement_eval.json`](reports/enhancement_eval.json) |
| **Sign OCR**, Turkish + English model | character error rate | **0.114** (English model only: 0.373) | 300 rendered Turkish signs (not photos) | [`ocr_eval.json`](reports/ocr_eval.json) |
| … by damage level | CER | clean 0.018, mild 0.073, hard 0.242 | same | [`ocr_eval.json`](reports/ocr_eval.json) |
| … ç ğ ı İ ö ş ü | letters reproduced correctly | 86.3% (English model only: 0.0%) | same | [`ocr_eval.json`](reports/ocr_eval.json) |
| … lexicon post-correction | CER, none → exact-skeleton → +fuzzy | 0.114 → 0.112 → 0.121 (pipeline default: `off`) | same | [`ocr_eval.json`](reports/ocr_eval.json) |
| **Scene composition** heuristic | mean abs. error of sky / vegetation fraction | 1.6% / 2.7% | 200 *drawn* scenes: a sanity check, not validation | [`composition_eval.json`](reports/composition_eval.json) |
| … against SegFormer on real photos | agreement | **pending** | Hugging Face blocked; `notebooks/colab_segformer_composition.ipynb` | not yet |
| **Latency**, full pipeline, CPU only (run pinned to 2 cores) | mean / p95 per image | 1.94 s / 3.21 s (OCR 1.45 s, anonymise 0.42 s) | 5 sample photos x 3, 0.66 MP | [`latency.json`](reports/latency.json) |
<!-- results:end -->

How to read these numbers:

- **Faces**: recall on Open Images, whose faces are mostly medium and large. On the 44
  faces under 24 px the default mode covers 77%; that is the case that matters most on a
  street and the evidence is thin. The WIDER FACE run is pending.
- **Plates**: there is no plate detector here. The default blurs the lower part of every
  detected vehicle. That covers 95% of the annotated plates and costs a lot of image area.
  A plate on a vehicle the detector misses, or a plate lying around without a vehicle, is
  not covered. The classical (edge/contour) plate finder I wrote covers a third and is off
  by default.
- **Counting**: an exact match in 36% of image/class pairs is weak. It is usable for "a
  few cars, a few people" and wrong for crowds (0% exact with ten or more people).
- **Enhancement**: measured on synthetic damage of known strength, because only then is
  there a reference to compare with. The diagnostic touched 8 of 40 undamaged photos.
- **OCR**: rendered signs, not photographs. On one real sample the pipeline read
  "KITSILANO BEACH" as "ITSILANO BEACH" (`reports/examples/signal_and_sign.card.json`).
- **Composition**: a sanity check on drawings. It says nothing about real photos.

![Face recall by configuration](reports/figures/face_recall.png)

## Status: what is and isn't verified

Verified by running it in the build environment (Linux, Python 3.13, CPU only):

- `ruff check .`, `ruff format --check .` and `pytest -q` pass. The suite uses drawn
  scenes and stub detectors, so it needs neither models nor network; tests that need the
  real models or Tesseract are skipped when those are absent.
- Every evaluation script in `scripts/` was run and its report is committed in `reports/`.
- The CLI was run on `samples/`, and the FastAPI service was started and called with
  `curl` (`/health`, `/`, `/analyze`, `/analyze?strict=true`, an invalid body).

Pending (needs datasets or models that were not reachable from the build environment):

- WIDER FACE recall for small faces: `notebooks/colab_benchmarks.ipynb`.
- Counting on the full COCO street subset: same notebook.
- Comparison of the composition heuristic with SegFormer:
  `notebooks/colab_segformer_composition.ipynb`. SegFormer weights carry a research
  licence, so this stays a notebook and is not part of the package.

Not verified:

- The Dockerfile was written but **not built**: no Docker daemon was available.
- The GitHub Actions workflow has not run on GitHub yet.
- The notebooks were written but not executed.
- Nothing was measured on Istanbul or other Turkish street photos, on night scenes, or on
  real photographs of Turkish signs.
- Latency was measured with the process pinned to 2 CPU cores on a shared machine.

## What makes it more than a notebook

- An installable package with a CLI, a typed configuration that rejects unknown keys, and
  a service with an upload page.
- Privacy properties are tests, not promises: `tests/test_privacy.py` checks that every
  ground-truth region of a drawn scene is altered, that later stages only see redacted
  pixels, and scans every file written to the output and temporary directories for an
  unredacted copy.
- Thresholds were chosen on a dev split and reported on a held-out split.
- Ablations are kept next to the result: always-on vs conditional enhancement, English vs
  Turkish OCR model, three post-correction modes, several face-detection schedules.
- Models are fetched by script and refused if the SHA-256 differs.

## Limitations

- **Blurring is best-effort, not a legal anonymisation guarantee.** A person can still be
  recognisable from clothing, build, gait, tattoos or context, and a missed face stays
  sharp. Check outputs before sharing them. See [docs/MODEL_CARD.md](docs/MODEL_CARD.md).
- Only faces, heads and plates are treated. House numbers, shop names, screens, documents
  and reflections are not.
- The vehicle band is blunt and removes useful pixels.
- Counting is box counting; it does not work for crowds.
- The composition numbers are a heuristic and are labelled as such in every card.
- About 2 seconds per image on CPU, most of it Tesseract.

## What was cut from the course version

- **Landmark matching** with hand-crafted local features (SIFT/ORB + RANSAC) did not
  work: the change in viewpoint, scale and lighting between a reference photo and a street
  photo is more than such descriptors tolerate. Doing it properly needs a learned
  retrieval model and a curated gallery, which is a different project.
- **Season transfer with a GAN** produces pictures, not measurements. A tool whose point
  is trustworthy output should not invent pixels.

## How this was built

Started as a university course project; rebuilt from scratch as a standalone tool.
Designed and directed by me; implemented with AI coding agents (Claude Code) orchestrated
through my own skill library (https://github.com/SIEM-06/claude-profession-skills).

## Reproduce

```bash
make install models test     # environment, models, lint + tests
make reports                 # enhancement (samples), composition, examples, latency, OCR
make data benchmarks         # ~300 MB download; faces, plates, counting, results table
make slides                  # docs/slides/slides.pptx and slides.pdf
```

More: [docs/DATA.md](docs/DATA.md) · [docs/MODEL_CARD.md](docs/MODEL_CARD.md) ·
[docs/architecture.md](docs/architecture.md) · [slides](docs/slides/slides.pdf) ·
[Türkçe anlatım](docs/tr/ANLATIM.md)

## Licence

Code: MIT, Copyright (c) 2026 Arda Furkan Deveci ([LICENSE](LICENSE)). The sample
photographs are CC BY 2.0 works of their authors and the models have their own licences:
see [ATTRIBUTION.md](ATTRIBUTION.md).

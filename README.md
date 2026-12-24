# street-scene-analyzer

Privacy-first street image analytics: a street photo is anonymised first (faces, heads,
licence plates), and only then counted, described and read. The output is an anonymised,
annotated image and a JSON "scene card".

![The page: an anonymised Istanbul street photo with coloured, named boxes and the counts shown as road signs, each with a likely range](docs/images/app.png)

*Photo: Maya-Anaïs Yataghène, CC BY 2.0. Heads and the lower part of every detected vehicle are
blurred before anything is counted, and every count comes with the range the true number
probably lies in. See [ATTRIBUTION.md](ATTRIBUTION.md).*

It names 25 things found on a street: person, car, taxi, minibus or van, bus, truck, ambulance,
motorcycle, bicycle, scooter, tram or train, boat, traffic light, traffic sign, street light,
traffic cone, bin, bench, flag, awning, umbrella, stroller, wheelchair, cat and dog.

## Try it in 30 seconds

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
sudo apt-get install -y tesseract-ocr tesseract-ocr-tur   # only needed for sign OCR
street-scene models                                       # downloads 2 model files (129 MB), checks SHA-256
street-scene analyze samples --out out                    # anonymised + annotated images, JSON cards
```

Other entry points:

```bash
street-scene anonymize photo.jpg --strict --out out   # redaction only; whole uncertain people are blurred
street-scene benchmark samples --repeat 3             # per-stage latency, writes no images
make serve                                            # the page above on http://127.0.0.1:8000
```

Or without installing anything but Docker (models and Tesseract are inside the image):

```bash
docker build -t street-scene-analyzer . && docker run --rm -p 8000:8000 street-scene-analyzer
```

On a weak machine, `street-scene models --fast` and `street-scene analyze --fast` use a three
times smaller detector that counts less well.

A real call against the running service (`make serve`), with the image fields left out:

```console
$ curl -s -X POST "http://127.0.0.1:8000/analyze?annotated=false" \
       -H "Content-Type: image/jpeg" --data-binary @samples/country_road_sign.jpg
{"card": {"privacy": {"anonymised": true, "mode": "default", "method": "blur",
    "redactions": {"plate_band": 1}, "redacted_area_fraction": 0.0001,
    "note": "Blurring is best-effort and not a legal anonymisation guarantee."},
  "counts": {"traffic sign": 1}, "count_ranges": {"traffic sign": [0, 3]},
  "objects": [{"label": "traffic sign", "score": 0.881, "box": [547, 411, 778, 497]}],
  "composition": {"method": "colour-position heuristic (not semantic segmentation)",
    "sky_fraction": 0.4738, "vegetation_fraction": 0.0005, "other_fraction": 0.5257},
  "signs": [{"text": "Siverek 14", "confidence": 79.0, "box": [553, 416, 762, 447]},
    {"text": "100", "confidence": 96.0, "box": [716, 464, 761, 480]}],
  "timings_ms": {"enhance": 99.21, "anonymise": 949.32, "count": 1.45, "compose": 6.99,
    "ocr": 1015.25, "card": 3.04, "total": 2075.26}, ...},
 "image_jpeg_base64": "..."}
```

The sign says "Siverek 14, Diyarbakır 100"; the reader missed "Diyarbakır". The one "plate band" is
a false alarm on something tiny: detectors run at a low threshold on purpose, because for privacy, blurring
a patch of field is cheaper than missing a plate.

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
| anonymise | YuNet face detector, D-FINE-L person/vehicle boxes, blur or fill | BSD-3-Clause, Apache-2.0 |
| count | the D-FINE-L boxes already found in stage 2, one threshold per label, a colour rule for yellow taxis, and count ranges learned from photos with known counts | Apache-2.0, [with a note](docs/MODELS.md) |
| compose | a colour/position heuristic, **not** semantic segmentation | MIT (this repo) |
| ocr | Tesseract 5 with `tur` + `eng` | Apache-2.0 |

No Ultralytics/YOLO code or weights are used (AGPL-3.0 would not fit an MIT repository).
The detector was trained on Objects365, whose terms have to be checked before commercial use.
Model sources and checksums: [docs/MODELS.md](docs/MODELS.md).

## Results

Every row is produced by a script in `scripts/` and read from a JSON file in `reports/`;
a test fails if this table differs from the generated one.

<!-- results:start -->
| What | Metric | Result | Evaluated on | Report |
|---|---|---|---|---|
| **Face anonymisation**, default mode | faces with ≥ 80% of the box redacted | **93.4%** | 816 faces, Open Images V7 val | [`anonymisation_eval.json`](reports/anonymisation_eval.json) |
| … `--strict` | same | 97.5% (redacts 30.3% of the image vs 15.9%) | same | [`anonymisation_eval.json`](reports/anonymisation_eval.json) |
| … detector at its stock threshold (0.9), one pass | same | 52.0% | same | [`anonymisation_eval.json`](reports/anonymisation_eval.json) |
| … street-context images only, default mode | same | 93.2% | 570 faces | [`anonymisation_eval.json`](reports/anonymisation_eval.json) |
| … faces under 24 px tall, default mode | same | 86.4% | only 44 faces: weak evidence | [`anonymisation_eval.json`](reports/anonymisation_eval.json) |
| … small faces on WIDER FACE | same | **pending** | dataset host blocked; `notebooks/colab_benchmarks.ipynb` | not yet |
| **Plate anonymisation**, vehicle band (default) | plates with ≥ 80% of the box redacted | **97.6%** (redacts 42.5% of these close-up images) | 412 plates, Open Images V7 val | [`anonymisation_eval.json`](reports/anonymisation_eval.json) |
| … classical plate detector only | same | 33.0% (redacts 6.8%) | same | [`anonymisation_eval.json`](reports/anonymisation_eval.json) |
| **Counting**, 16 labels, D-FINE-L | exact count per photo and label | **59.9%** (±1: 89.4%, average miscount 0.61) | 665 Open Images V7 street photos (test half) | [`counting_eval.json`](reports/counting_eval.json) |
| … the 7 labels that v0.2 knew | average miscount per photo and label | 0.55 (v0.2, YOLOX-l: 0.57); exact 62.8% (v0.2: 62.3%) | same | [`counting_eval.json`](reports/counting_eval.json) |
| … people | people miscounted per photo | 0.3 when 1 to 3 are there, 1.3 when 4 to 9 are there | 134 and 38 photos | [`counting_eval.json`](reports/counting_eval.json) |
| … range on the card | true count inside the range (target 80%) | **88.2%**, on average 1.3 wide | 888 counts, same photos | [`counting_eval.json`](reports/counting_eval.json) |
| … `--fast` (D-FINE-S) | exact count per photo and label | 53.7% (±1: 87.0%, average miscount 0.71) | same | [`counting_eval.json`](reports/counting_eval.json) |
| **Taxi** colour rule, Turkish streets | precision / recall | **87% / 80%** | 25 taxis among 165 cars in 58 photos | [`counting_eval.json`](reports/counting_eval.json) |
| … streets worldwide, where taxis come in any colour | same | 56% / 56% | 52 taxis among 540 cars | [`counting_eval.json`](reports/counting_eval.json) |
| **Enhancement**, haze | SSIM before → after | 0.665 → 0.901 (always-on: 0.745) | 40 held-out COCO val2017 photos, synthetic damage | [`enhancement_eval.json`](reports/enhancement_eval.json) |
| … low light | same | 0.540 → 0.747 (always-on: 0.767) | same | [`enhancement_eval.json`](reports/enhancement_eval.json) |
| … noise (σ = 15) | same | 0.724 → 0.779 (always-on: 0.601) | same | [`enhancement_eval.json`](reports/enhancement_eval.json) |
| … undamaged photos | photos left bit-identical | 30 of 40 (always-on SSIM: 0.743) | same | [`enhancement_eval.json`](reports/enhancement_eval.json) |
| **Sign OCR**, Turkish + English model | character error rate | **0.114** (English model only: 0.373) | 300 rendered Turkish signs (not photos) | [`ocr_eval.json`](reports/ocr_eval.json) |
| … by damage level | CER | clean 0.018, mild 0.073, hard 0.242 | same | [`ocr_eval.json`](reports/ocr_eval.json) |
| … ç ğ ı İ ö ş ü | letters reproduced correctly | 86.3% (English model only: 0.0%) | same | [`ocr_eval.json`](reports/ocr_eval.json) |
| … lexicon post-correction | CER, none → exact-skeleton → +fuzzy | 0.114 → 0.112 → 0.121 (pipeline default: `off`) | same | [`ocr_eval.json`](reports/ocr_eval.json) |
| **Scene composition** heuristic | mean abs. error of sky / vegetation fraction | 1.5% / 2.6% | 200 *drawn* scenes: a sanity check, not validation | [`composition_eval.json`](reports/composition_eval.json) |
| … against SegFormer on real photos | agreement | **pending** | Hugging Face blocked; `notebooks/colab_segformer_composition.ipynb` | not yet |
| **Latency**, full pipeline, CPU only (run pinned to 2 cores) | mean / p95 per image | 1.98 s / 4.46 s (OCR 1.55 s, anonymise 0.35 s); `--fast`: 1.84 s | 6 sample photos x 3, 0.78 MP | [`latency.json`](reports/latency.json) |
<!-- results:end -->

How to read these numbers:

- **Faces**: recall on Open Images, whose faces are mostly medium and large. On the 44
  faces under 24 px the default mode covers 86%; that is the case that matters most on a
  street and the evidence is thin. The WIDER FACE run is pending.
- **Plates**: there is no plate detector here. The default blurs the lower part of every
  detected vehicle. That covers 98% of the annotated plates and costs a lot of image area.
  A plate on a vehicle the detector misses, or a plate lying around without a vehicle, is
  not covered. The classical (edge/contour) plate finder I wrote covers a third and is off
  by default.
- **Counting**: v0.3 is not more accurate than v0.2 on the labels both know. Cars, people and
  traffic lights got better, trucks and motorcycles got worse, and the average is the same. The gain is
  the 17 labels v0.2 did not have, such as minibus, taxi, traffic sign and street light.
  Weakest: traffic signs (small ones are missed) and minibuses (the exact number is right in
  40% of photos). Only 2 of the 665 test photos show ten or more people, so this benchmark says
  nothing about crowds.
- **Ranges**: `"car": 9` comes with a low and a high number. On photos the ranges had never
  seen, 88% of them held the true count. Labels with too few photos to learn from get no range.
- **Taxis**: a car is called a taxi when enough of it is taxi yellow. That fits Turkey
  and fails where taxis are black or white, as the second taxi row shows. The Turkish boxes
  were checked by hand, and there are only 25 taxis among them.
- **Enhancement**: measured on synthetic damage of known strength, because only then is
  there a reference to compare with. The diagnostic touched 10 of 40 undamaged photos.
- **OCR**: rendered signs, not photographs. On the real samples it read "Siverek 14", "Samsun" and
  "Istanbul" and missed "Diyarbakır" and "Kızılay" (`reports/examples/`).
- **Composition**: a sanity check on drawings. It says nothing about real photos.

![Face recall by configuration](reports/figures/face_recall.png)

## Status: what is and isn't verified

Verified by running it (Linux, Python 3.13, CPU only):

- `ruff check .`, `ruff format --check .` and `pytest -q` pass: 145 tests, including the ones
  that need the real models and Tesseract. In CI those two groups are skipped.
- GitHub Actions runs the tests on Python 3.11 and 3.14, builds the Docker image, starts it and
  checks its answer for two sample photos.
- Every evaluation script in `scripts/` was run and its report is committed in `reports/`. The
  OCR report is from v0.1 and the enhancement report from v0.2; nothing they measure changed.
- The page was used in a browser, on a desktop and a phone-sized window.

Pending (needs datasets or models that were not reachable from the build environment):

- WIDER FACE recall for small faces: `notebooks/colab_benchmarks.ipynb`.
- Comparison of the composition heuristic with SegFormer:
  `notebooks/colab_segformer_composition.ipynb`. SegFormer weights carry a research
  licence, so this stays a notebook and is not part of the package.

Not verified:

- The two notebooks were written but not executed.
- On street photos from Turkey only the taxi rule was measured. Counting, faces and plates were
  measured on photos from around the world. Night scenes and real Turkish signs were not measured.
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
- Counting is box counting. In crowds it misses people who stand behind others; use the range,
  not the number.
- The composition numbers are a heuristic and are labelled as such in every card.
- A tram is often called a bus, and a far-away traffic jam is counted far too low.
- About 2 seconds per image on two CPU cores, most of it for reading signs.

## Tried and dropped

- **Zooming into crowds** (v0.2): four overlapping tiles per photo, merged with the full view.
  Five times the detector work for an error of 0.79 instead of 0.80.
- **Separate thresholds for `--fast`** (v0.3): the small detector would like slightly lower ones. On
  the test half that gives 54.9% exact counts instead of 53.7%, not enough for a second table.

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
make data benchmarks         # ~1 GB download; faces, plates, counting, results table
make slides                  # docs/slides/slides.pptx and slides.pdf
```

More: [docs/DATA.md](docs/DATA.md) · [docs/MODEL_CARD.md](docs/MODEL_CARD.md) ·
[docs/architecture.md](docs/architecture.md) · [slides](docs/slides/slides.pdf) ·
[Türkçe anlatım](docs/tr/ANLATIM.md)

## Licence

Code: MIT, Copyright (c) 2026 Arda Furkan Deveci ([LICENSE](LICENSE)). The sample
photographs are CC BY 2.0 works of their authors and the models have their own licences:
see [ATTRIBUTION.md](ATTRIBUTION.md).

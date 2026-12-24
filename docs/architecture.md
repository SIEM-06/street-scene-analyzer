# Architecture

## One picture

```mermaid
flowchart LR
    IN[/"street photo<br/>(file or upload, in memory)"/] --> E

    subgraph P["Pipeline (street_scene.pipeline.Pipeline)"]
        direction LR
        E["1 enhance<br/>diagnose, then fix<br/>only what is wrong"]
        A["2 anonymise<br/>faces, heads, people (strict),<br/>plate band"]
        C["3 count<br/>objects per class<br/>+ likely range"]
        S["4 compose<br/>sky / vegetation<br/>heuristic"]
        O["5 ocr<br/>sign text,<br/>Turkish"]
        K["6 card<br/>JSON + annotated image"]
        E --> A --> C --> S --> O --> K
    end

    DFINE[("D-FINE-L<br/>Apache-2.0")] -. boxes only .-> A
    YUNET[("YuNet<br/>BSD-3-Clause")] -. boxes only .-> A
    A -. "object boxes<br/>(no pixels)" .-> C
    TESS[("Tesseract tur+eng<br/>Apache-2.0")] -.-> O

    K --> IMG[/"anonymised image"/]
    K --> CARD[/"scene card (JSON)"/]

    classDef privacy fill:#fde2e4,stroke:#c1121f,color:#111;
    class A privacy;
```

Everything to the right of **anonymise** only ever sees redacted pixels, and only the two
outputs on the far right leave the process.

## The stage interface

Every stage is a class with a `name` and a `run(ctx)` method
(`src/street_scene/stages/base.py`). Calling a stage times it and writes the duration into
`ctx.timings_ms`. Stages register themselves with `@register_stage`; the pipeline builds
the enabled ones from the configuration in a fixed order.

```python
@register_stage
class ComposeStage(Stage):
    name = "compose"

    def run(self, ctx: SceneContext) -> None:
        ctx.composition = composition(ctx.image, self.config.compose.work_width)
```

State travels in one `SceneContext` object: the current image, detections, redactions,
counts, composition, text lines, timings, warnings and finally the card. Switching a stage
off is one line of YAML (`ocr: {enabled: false}`); unknown keys are rejected so a typo
cannot silently disable something.

Models are reached through `Resources`, which loads them lazily and accepts replacements.
That is how the test-suite runs the whole pipeline in CI without any model file: it injects
stub detectors that return the ground truth of drawn scenes.

## Why this order

| Decision | Reason |
|---|---|
| **enhance before anonymise** | A dark or hazy photo hides faces from the detector. Fixing exposure first is a recall measure for privacy, not only cosmetics. Enhancement is conditional, so a good photo passes through bit-identical. |
| **object detection inside anonymise** | Plates are located through vehicle boxes and the head/person fallbacks need person boxes. The detector therefore runs on pre-redaction pixels, but only its *boxes* are kept. The count stage reuses those boxes, so blurring the lower part of each car does not cost counting accuracy and the detector runs once. |
| **OCR after anonymise** | Tesseract receives the image through a temporary file. Because OCR runs after redaction, that file never contains an original face or plate, and plate text cannot end up in the card. Text whose centre lies inside a vehicle box is dropped as well. |
| **card last** | It only assembles what earlier stages measured, plus per-stage timings. |

## Privacy mechanics

1. `Pipeline` refuses to be constructed with `anonymise.enabled: false` unless
   `allow_unanonymised_output: true` is set explicitly, and `write_outputs` refuses a
   context that did not pass the anonymise stage.
2. The anonymise stage replaces `ctx.image`; no reference to the incoming array is stored
   in the context.
3. Obfuscation (`redact.obfuscate`) averages each region down to at most 4 cells along its
   short side and then smooths it, or fills it with a constant colour (`--method fill`).
   Pixels outside the regions are returned bit-for-bit.
4. The API reads the upload as a raw request body with a size limit, decodes it from
   memory and returns only the redacted result. Multipart uploads are deliberately not
   accepted because multipart parsers spool large files to disk.
5. The scene card contains boxes, counts and text, never pixels or crops, and no face
   landmarks or embeddings are computed at any point.

The properties in points 1-4 are tested in `tests/test_privacy.py` and
`tests/test_cli_api.py`, including a scan of every file written to the output and
temporary directories.

## Anonymisation logic

```mermaid
flowchart TD
    F["face detections<br/>score >= 0.30, full image + tiles"] --> R1["redact face box + 25 % margin"]
    P["person boxes<br/>score >= 0.25"] --> Q{"face found in the<br/>upper half of the box?"}
    Q -- "yes" --> R1
    Q -- "no, default mode" --> R2["redact the head band<br/>(top 22 % of the box)"]
    Q -- "no or weak, strict mode" --> R3["redact the whole person box"]
    V["vehicle boxes<br/>car, taxi, minibus, bus,<br/>truck, ambulance, motorcycle"] --> R4["redact the lower band<br/>(from 35 % down)"]
    V -- "strict / heuristic mode" --> R5["also redact classical<br/>plate candidates"]
```

## From 365 classes to 25 labels

The detector knows 365 kinds of objects, most of which are never seen on a street. `labels.py` maps
33 of them to 24 labels a reader would use (Car, SUV and Sports Car
all become "car"). When two boxes with different names lie on the same object, only the surer one is
kept, so one vehicle is not counted once as a car and once as a van.

The 25th label, **taxi**, does not exist in Objects365. `taxi.py` looks at the pixels of each car box and
calls it a taxi when at least 15% of the ones in the middle are taxi yellow. That share was chosen on the dev half.

## Counts with a range

A box detector that reports 12 people has usually missed some; one that reports 2 is usually
right. `scripts/eval_counting.py` compares detected and true counts on the dev half of the
benchmark and keeps, for every reported count, the band that held the true number in 80% of
those photos (`src/street_scene/data/count_ranges.json`). The count stage looks the band up.
It gives none when the threshold was changed, when the class was never measured, or when too
few photos had such a count. The test half checks the promise: 88.2% of
888 ranges held the true count.

## Module map

| Path | Responsibility |
|---|---|
| `street_scene/pipeline.py` | `Pipeline`, `Resources`, output writing, the privacy interlocks |
| `street_scene/stages/` | one file per stage plus the registry |
| `street_scene/detectors/` | YuNet and D-FINE on ONNX Runtime, NMS, tiling |
| `street_scene/labels.py` | the 25 labels, their colours, and which Objects365 classes feed them |
| `street_scene/taxi.py` | the yellow-car rule |
| `street_scene/enhance_ops.py` | diagnostics (exposure, contrast, haze, noise, cast) and operations |
| `street_scene/count_ranges.py` | learning and looking up the likely range of a count |
| `street_scene/redact.py` | obfuscation, head/vehicle bands, plate candidates |
| `street_scene/compose_heuristic.py` | sky and vegetation masks |
| `street_scene/ocr_engine.py`, `textnorm.py` | Tesseract wrapper, plate proposals, Turkish text rules |
| `street_scene/metrics.py` | PSNR, SSIM, CER, word accuracy, coverage |
| `street_scene/synth.py` | rendered signs and drawn scenes with ground truth |
| `street_scene/cli.py`, `api.py` | Typer CLI and FastAPI service |
| `scripts/` | model/data download and the evaluation scripts |

## Experiments that did not earn a place

Two modules of the original course project are deliberately absent.

- **Landmark recognition by local features** (SIFT/ORB/AKAZE matching with RANSAC). In the
  course version it did not recognise the test landmarks: viewpoint, scale and
  lighting changes between a reference photo and a street-level photo are larger than
  hand-crafted descriptors tolerate, and every new landmark needs its own reference set. A
  working version would need a learned retrieval model and a curated gallery, which is a
  different product.
- **Season transfer with a CycleGAN** (summer to winter). It produces pictures, not
  information: nothing in a scene card can be measured from a generated image, and an
  analytics tool that invents pixels undermines the trust the anonymisation step is trying
  to earn.

A third candidate was built and measured here and then demoted: the **classical plate
detector** (`plates: heuristic`). It is kept as an option, but the default is the blunt
vehicle band because the heuristic covers far fewer plates (numbers in
`reports/anonymisation_eval.json`).

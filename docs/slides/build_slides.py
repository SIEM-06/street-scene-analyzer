#!/usr/bin/env python3
"""Build docs/slides/slides.pptx (and slides.pdf via LibreOffice) from the reports.

Every number on the slides is read from the JSON files in ``reports/`` at build time, so
the deck cannot drift from the measured results. Run after the evaluation scripts:

    python docs/slides/build_slides.py
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
OUT = Path(__file__).resolve().parent

INK = RGBColor(0x1B, 0x1F, 0x24)
MUTED = RGBColor(0x57, 0x60, 0x6A)
ACCENT = RGBColor(0x1F, 0x5F, 0x8B)
RED = RGBColor(0xB4, 0x23, 0x18)
PANEL = RGBColor(0xF1, 0xF4, 0xF7)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Liberation Sans"
W, H = 13.333, 7.5


def load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


class Deck:
    def __init__(self) -> None:
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(W), Inches(H)
        self.count = 0

    def slide(self, title: str, kicker: str = ""):
        slide = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        self.count += 1
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.22), Inches(H))
        bar.fill.solid()
        bar.fill.fore_color.rgb = ACCENT
        bar.line.fill.background()
        if kicker:
            self.text(slide, kicker.upper(), 0.6, 0.38, 12, 0.35, size=13, colour=ACCENT, bold=True)
        self.text(slide, title, 0.6, 0.68, 12.2, 0.95, size=32, bold=True)
        self.text(
            slide, f"street-scene-analyzer  ·  {self.count}", 0.6, 7.02, 12.2, 0.3,
            size=11, colour=MUTED,
        )  # fmt: skip
        return slide

    def text(self, slide, content, x, y, w, h, size=20, colour=INK, bold=False,
             align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, font=FONT):  # fmt: skip
        box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        frame = box.text_frame
        frame.word_wrap = True
        frame.vertical_anchor = anchor
        frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
        lines = content if isinstance(content, list) else [content]
        for i, line in enumerate(lines):
            para = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            para.alignment = align
            para.space_after = Pt(size * 0.45)
            run = para.add_run()
            run.text = line
            run.font.size, run.font.bold, run.font.name = Pt(size), bold, font
            run.font.color.rgb = colour
        return box

    def bullets(self, slide, items, x, y, w, h, size=20):
        return self.text(slide, [f"•  {item}" for item in items], x, y, w, h, size=size)

    def panel(self, slide, x, y, w, h, colour=PANEL):
        shape = slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)
        )
        shape.adjustments[0] = 0.06
        shape.fill.solid()
        shape.fill.fore_color.rgb = colour
        shape.line.fill.background()
        return shape

    def stat(self, slide, value, label, x, y, w=2.9, h=1.55, colour=ACCENT):
        self.panel(slide, x, y, w, h)
        self.text(slide, value, x + 0.2, y + 0.14, w - 0.4, 0.75, size=34, bold=True, colour=colour)
        self.text(slide, label, x + 0.2, y + 0.92, w - 0.4, 0.6, size=13, colour=MUTED)

    def picture(self, slide, path: Path, x, y, max_w, max_h):
        """Place an image scaled to fit inside the given box, centred."""
        from PIL import Image

        with Image.open(path) as image:
            iw, ih = image.size
        scale = min(max_w / iw, max_h / ih)
        w, h = iw * scale, ih * scale
        slide.shapes.add_picture(
            str(path),
            Inches(x + (max_w - w) / 2),
            Inches(y + (max_h - h) / 2),
            Inches(w),
            Inches(h),
        )

    def table(self, slide, rows, x, y, w, col_widths, size=15, row_h=0.46):
        shape = slide.shapes.add_table(
            len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows))
        )
        table = shape.table
        for c, width in enumerate(col_widths):
            table.columns[c].width = Inches(width)
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                cell = table.cell(r, c)
                cell.text = str(value)
                cell.margin_left = cell.margin_right = Inches(0.1)
                cell.margin_top = cell.margin_bottom = Inches(0.05)
                cell.fill.solid()
                cell.fill.fore_color.rgb = ACCENT if r == 0 else (PANEL if r % 2 == 0 else WHITE)
                para = cell.text_frame.paragraphs[0]
                para.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
                run = para.runs[0]
                run.font.size, run.font.name, run.font.bold = Pt(size), FONT, r == 0
                run.font.color.rgb = WHITE if r == 0 else INK
        return table


def build() -> Path:
    enhance = load("enhancement_eval.json")
    anon = load("anonymisation_eval.json")
    counting = load("counting_eval.json")
    comp = load("composition_eval.json")
    ocr = load("ocr_eval.json")
    latency = load("latency.json")
    card = json.loads(
        (REPORTS / "examples" / "aqueduct_traffic.card.json").read_text(encoding="utf-8")
    )
    d = Deck()

    # 1 ------------------------------------------------------------------ title
    s = d.prs.slides.add_slide(d.prs.slide_layouts[6])
    d.count += 1
    band = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(W), Inches(H))
    band.fill.solid()
    band.fill.fore_color.rgb = ACCENT
    band.line.fill.background()
    d.text(s, "street-scene-analyzer", 0.9, 2.0, 11.5, 1.2, size=54, bold=True, colour=WHITE)
    d.text(s, "Privacy-first street image analytics", 0.9, 3.25, 11.5, 0.7, size=30, colour=WHITE)
    d.text(
        s, "Anonymise first. Count, measure and read afterwards.", 0.9, 4.05, 11.5, 0.6,
        size=22, colour=RGBColor(0xDC, 0xE9, 0xF3),
    )  # fmt: skip
    d.text(
        s, "Arda Furkan Deveci  ·  github.com/SIEM-06", 0.9, 6.3, 11.5, 0.4, size=16,
        colour=RGBColor(0xDC, 0xE9, 0xF3),
    )  # fmt: skip

    # 2 ---------------------------------------------------------------- problem
    s = d.slide("Street photos are full of people who never agreed to be data", "The problem")
    d.bullets(
        s,
        [
            "A city wants counts, greenery and sign text, not faces and plates.",
            "Usual order: analyse, store, blur later (or never).",
            "Here redaction is stage 2 of 6: nothing is counted, read or written before it.",
            "Detectors hand on boxes only. No recognition, no crops, no embeddings.",
        ],
        0.6, 1.85, 5.6, 3.9, size=20,
    )  # fmt: skip
    d.picture(s, FIGURES / "synthetic_before_after_default.png", 6.5, 1.9, 6.4, 3.2)
    d.text(
        s,
        "Drawn test scene: texture patches stand in for faces and plates. One 'face' is "
        "deliberately missed by the detector and is caught by the head fallback.",
        6.5, 5.2, 6.4, 0.9, size=13, colour=MUTED,
    )  # fmt: skip

    # 3 ----------------------------------------------------------- architecture
    s = d.slide("Six stages, one interface, every stage switchable", "Architecture")
    stages = [
        ("1 enhance", "only when a\ndiagnostic fires", False),
        ("2 anonymise", "faces, heads,\nplate band", True),
        ("3 count", "25 labels\n+ likely range", False),
        ("4 compose", "sky / green\nheuristic", False),
        ("5 ocr", "Tesseract\ntur + eng", False),
        ("6 card", "JSON +\nannotated image", False),
    ]
    x0, bw, gap = 0.6, 1.9, 0.19
    for i, (name, detail, privacy) in enumerate(stages):
        x = x0 + i * (bw + gap)
        d.panel(s, x, 2.0, bw, 1.75, RGBColor(0xFD, 0xE2, 0xE4) if privacy else PANEL)
        d.text(s, name, x + 0.12, 2.12, bw - 0.24, 0.45, size=19, bold=True,
               colour=RED if privacy else ACCENT)  # fmt: skip
        d.text(s, detail, x + 0.12, 2.68, bw - 0.24, 1.0, size=14, colour=INK)
        if i < len(stages) - 1:
            d.text(s, "›", x + bw - 0.02, 2.5, gap + 0.04, 0.6, size=26, colour=MUTED,
                   align=PP_ALIGN.CENTER)  # fmt: skip
    d.bullets(
        s,
        [
            "Each stage: a class with run(ctx), timed automatically, on/off in YAML.",
            "After stage 2 the context holds redacted pixels only; OCR's temp file is safe.",
            "Object boxes found during stage 2 are reused by stage 3: one detector pass.",
            "Surfaces: CLI (analyze / anonymize / benchmark), FastAPI, a page with sample photos.",
        ],
        0.6, 4.15, 12.2, 2.6, size=18,
    )  # fmt: skip

    # 4 ------------------------------------------------------------ enhancement
    test = enhance.get("coco_test", enhance["samples"])["by_degradation"]
    s = d.slide("Enhance only what is broken", "Enhancement")
    d.picture(s, FIGURES / "enhancement.png", 0.5, 1.75, 8.3, 4.5)
    held = "held-out COCO photos" if "coco_test" in enhance else "sample photos"
    d.bullets(
        s,
        [
            f"Haze: SSIM {test['haze']['none']['ssim']:.2f} → "
            f"{test['haze']['conditional']['ssim']:.2f}; low light "
            f"{test['low_light']['none']['ssim']:.2f} → "
            f"{test['low_light']['conditional']['ssim']:.2f} ({held}).",
            f"Always-on pipeline ruins clean photos: SSIM {test['clean']['always']['ssim']:.2f} "
            f"vs {test['clean']['conditional']['ssim']:.2f} conditional.",
            f"Diagnostic left {test['clean']['images_left_untouched']} of "
            f"{enhance.get('coco_test', enhance['samples'])['images']} clean photos untouched; "
            "dark night shots still trigger gamma.",
        ],
        9.0, 1.85, 3.9, 4.6, size=16,
    )  # fmt: skip
    d.text(
        s,
        "Controlled synthetic damage, scored against the undamaged photo. "
        "Source: reports/enhancement_eval.json",
        0.6, 6.35, 8.2, 0.6, size=13, colour=MUTED,
    )  # fmt: skip

    # 5 ---------------------------------------------------------- anonymisation
    faces, plates = anon["faces"], anon["plates"]
    fc, pc = faces["configs"], plates["configs"]
    default_face = fc["tiles + head fallback (default)"]
    small = default_face["by_face_height"]["<24 px"]
    s = d.slide("Anonymisation: tuned for recall, honest about the rest", "Anonymisation")
    d.picture(s, FIGURES / "face_recall.png", 0.5, 1.7, 7.4, 3.5)
    d.stat(s, pct(default_face["overall"]["recall"]), "faces covered, default mode", 8.2, 1.8, 2.3)
    d.stat(s, pct(fc["strict (zoomed tiles, whole persons)"]["overall"]["recall"]),
           "faces covered, --strict", 10.7, 1.8, 2.3)  # fmt: skip
    d.stat(s, pct(pc["band (default)"]["overall"]["recall"]),
           "plates covered by the vehicle band", 8.2, 3.55, 2.3)  # fmt: skip
    d.stat(s, pct(pc["heuristic only"]["overall"]["recall"]),
           "plates by classical detector: demoted", 10.7, 3.55, 2.3, colour=RED)  # fmt: skip
    d.bullets(
        s,
        [
            f"Covered = at least 80% of the box redacted. {faces['faces_scored']} faces, "
            f"{plates['plates_scored']} plates, Open Images V7 validation.",
            f"Weak spot: faces under 24 px, {pct(small['recall'], 0)} of only {small['n']} "
            "examples. WIDER FACE run is pending (Colab notebook).",
            "Best-effort blurring, not a legal anonymisation guarantee.",
        ],
        0.6, 5.35, 12.3, 1.6, size=15,
    )  # fmt: skip

    # 6 ---------------------------------------------------------------- labels
    old, turkey = counting["baseline_v0_2"]["test"]["overall"], counting["taxi"]["turkey"]
    now = counting["detectors"]["accurate"]
    s = d.slide("From 8 labels to 25, the ones a street here needs", "Labels")
    d.picture(s, REPORTS / "examples" / "sunset_avenue.annotated.jpg", 0.5, 1.8, 7.3, 4.9)
    d.stat(s, f"{pct(turkey['precision'], 0)} / {pct(turkey['recall'], 0)}",
           "taxi precision / recall, Turkish streets", 8.1, 1.8, 4.8, 1.4)  # fmt: skip
    d.bullets(
        s,
        [
            "New: taxi, minibus, ambulance, tram, traffic sign, street light, bin and more.",
            "On the 7 labels both versions know, the average miscount hardly moved: "
            f"{now['test_shared_labels']['mae']:.2f} now, {old['mae']:.2f} before.",
            "The detector has no taxi class. A car with enough yellow is one: checked by hand on "
            f"{turkey['taxis']} taxis and {turkey['other_cars']} other cars.",
            "A yellow private car fools it, and so do black taxis.",
        ],
        8.1, 3.4, 4.8, 3.4, size=16,
    )  # fmt: skip
    d.text(s, "Photo: Maya-Anaïs Yataghène, CC BY 2.0.", 0.6, 6.7, 7.0, 0.35, size=12, colour=MUTED)

    # 7 --------------------------------------------------------------- counting
    t, ranges = now["test"], now["ranges_on_test"]["all"]
    signs = t["by_label"]["traffic sign"]
    s = d.slide("A count that says how far off it may be", "Counting")
    d.picture(s, FIGURES / "counting.png", 0.5, 1.75, 8.2, 3.3)
    d.stat(s, pct(ranges["hit"], 0), "of ranges hold the true count", 9.0, 1.8, 3.9, 1.4)
    d.stat(s, pct(t["overall"]["exact"], 0), "exactly right", 9.0, 3.35, 1.85, 1.4)
    d.stat(s, pct(t["overall"]["within1"], 0), "within ±1", 11.05, 3.35, 1.85, 1.4)
    d.bullets(
        s,
        [
            f"Thresholds and ranges learned on {counting['images']['dev']} photos, measured on "
            f"{counting['images']['test']} others (Open Images V7).",
            f"Better than v0.2 on cars, people and traffic lights, worse on trucks, motorcycles. "
            f"Weakest: traffic signs, {signs['mae']:.1f} miscounted per photo.",
            "Only two test photos show ten or more people: no claim about crowds.",
        ],
        0.6, 5.2, 12.3, 1.7, size=16,
    )  # fmt: skip

    # 8 ------------------------------------------------------------ composition
    syn = comp["synthetic"]
    s = d.slide("Scene composition: a labelled heuristic, not segmentation", "Scene composition")
    d.bullets(
        s,
        [
            "Sky: smooth blue, pale or sunset regions connected to the top edge.",
            "Vegetation: excess-green index with a hue and saturation gate.",
            f"On {syn['scenes']} drawn scenes: sky error {pct(syn['sky_fraction_mae'])}, "
            f"vegetation error {pct(syn['vegetation_fraction_mae'])} of the frame.",
            "That only proves it does what it was designed to do. No real-photo ground truth yet.",
            "Known misses: fog, night, white walls, green cars and awnings.",
        ],
        0.6, 1.85, 6.6, 4.6, size=18,
    )  # fmt: skip
    rows = [["Sample photo", "sky", "green"]]
    for name, row in list(comp["sample_photos_no_ground_truth"].items()):
        rows.append([name.replace(".jpg", ""), pct(row["sky_fraction"], 0),
                     pct(row["vegetation_fraction"], 0)])  # fmt: skip
    d.table(s, rows, 7.6, 1.9, 5.3, [3.1, 1.1, 1.1], size=14, row_h=0.44)
    d.text(
        s,
        "SegFormer comparison is ready as a Colab notebook; its weights are research-licence "
        "only, so it is not part of the MIT package.",
        7.6, 5.2, 5.3, 1.2, size=14, colour=MUTED,
    )  # fmt: skip

    # 9 -------------------------------------------------------------------- ocr
    variants = ocr["test"]["variants"]
    engine = ocr["summary"]["engine"]
    base, best = variants["eng_only (frame+plates)"], variants[engine]
    fuzzy = variants[f"{engine} + post:skeleton+fuzzy"]
    skeleton = variants[f"{engine} + post:skeleton"]
    s = d.slide("Turkish signs: the language model matters more than clever fixes", "Sign OCR")
    rows = [
        ["Rendered signs, test set", "CER", "Words right", "ç ğ ı İ ö ş ü kept"],
        ["English model only", f"{base['all']['cer']:.3f}", pct(base["all"]["word_accuracy"], 0),
         pct(base["all"]["turkish_letter_accuracy"], 0)],
        ["Turkish + English model", f"{best['all']['cer']:.3f}",
         pct(best["all"]["word_accuracy"], 0), pct(best["all"]["turkish_letter_accuracy"], 0)],
        ["  + lexicon post-correction (exact)", f"{skeleton['all']['cer']:.3f}",
         pct(skeleton["all"]["word_accuracy"], 0),
         pct(skeleton["all"]["turkish_letter_accuracy"], 0)],
        ["  + one-edit fuzzy rule", f"{fuzzy['all']['cer']:.3f}",
         pct(fuzzy["all"]["word_accuracy"], 0), pct(fuzzy["all"]["turkish_letter_accuracy"], 0)],
    ]  # fmt: skip
    d.table(s, rows, 0.6, 1.85, 7.4, [3.5, 1.0, 1.3, 1.6], size=14, row_h=0.5)
    d.picture(s, FIGURES / "rendered_signs.jpg", 8.2, 1.85, 4.7, 1.0)
    d.bullets(
        s,
        [
            f"By damage level, CER: clean {best['level:clean']['cer']:.3f}, "
            f"mild {best['level:mild']['cer']:.3f}, hard {best['level:hard']['cer']:.3f}.",
            "Post-correction chosen on the dev set: "
            f"'{ocr['summary']['post_correction_selected_on_dev']}'.",
            "Cropping flat rectangular plates before reading was the step that mattered.",
            f"{ocr['test']['n']} rendered signs, not real photos. Real signs are harder.",
        ],
        0.6, 4.55, 12.3, 2.3, size=16,
    )  # fmt: skip

    # 10 ----------------------------------------------------------- example card
    s = d.slide("One photo in, one anonymised image and one scene card out", "Example")
    d.picture(s, REPORTS / "examples" / "aqueduct_traffic.annotated.jpg", 0.5, 1.8, 7.6, 4.2)
    excerpt = {
        "privacy": {k: card["privacy"][k] for k in ("anonymised", "mode", "redactions",
                                                    "redacted_area_fraction")},
        "counts": card["counts"],
        "count_ranges": {k: card["count_ranges"][k] for k in ("person", "car")},
        "composition": {k: card["composition"][k] for k in ("sky_fraction",
                                                            "vegetation_fraction")},
        "signs": [sign["text"] for sign in card["signs"]],
    }  # fmt: skip
    d.panel(s, 8.3, 1.8, 4.6, 5.05)
    lines = []
    for section, content in excerpt.items():
        if isinstance(content, dict):
            lines.append(f"{section}:")
            lines += [f"  {k}: {json.dumps(v, ensure_ascii=False)}" for k, v in content.items()]
        else:
            lines.append(f"{section}: {json.dumps(content, ensure_ascii=False)}")
    d.text(s, lines, 8.45, 1.9, 4.3, 4.85, size=10.5, font="Liberation Mono")
    stages_ms = latency["stages"]
    d.text(
        s,
        f"Photo: Jerome Bon, CC BY 2.0, cropped. "
        f"Mean latency on CPU (2 cores): {stages_ms['total']['mean_ms'] / 1000:.1f} s per image, "
        f"of which OCR {stages_ms['ocr']['mean_ms'] / 1000:.1f} s.",
        0.6, 6.1, 7.5, 0.8, size=14, colour=MUTED,
    )  # fmt: skip

    # 11 ---------------------------------------------------------------- failed
    s = d.slide("What failed, and what was cut", "Dead ends")
    rows = [
        ["Idea", "What happened", "Decision"],
        ["Landmark matching\n(SIFT / ORB + RANSAC)", "Course version: no test landmark recognised",
         "Cut: needs learned retrieval and a gallery"],
        ["Season transfer (CycleGAN)", "Makes pictures, measures nothing",
         "Cut: invented pixels do not belong in analytics"],
        ["Classical plate detector",
         f"Covers {pct(pc['heuristic only']['overall']['recall'], 0)} of plates",
         f"Demoted: band covers {pct(pc['band (default)']['overall']['recall'], 0)}"],
        ["Fuzzy OCR post-correction",
         f"CER {best['all']['cer']:.3f} → {fuzzy['all']['cer']:.3f} (worse)",
         "Off: it rewrites correct words"],
    ]  # fmt: skip
    d.table(s, rows, 0.6, 1.85, 12.3, [3.4, 4.6, 4.3], size=15, row_h=0.82)
    d.text(
        s,
        "The last two were measured here (numbers in reports/). The first two are lessons "
        "from the course version.",
        0.6, 6.2, 12.3, 0.5, size=16, colour=MUTED,
    )  # fmt: skip

    # 12 -------------------------------------------------------------- licences
    s = d.slide("Licences and ethics", "Responsible use")
    rows = [
        ["Component", "Licence"],
        ["This repository", "MIT"],
        ["YuNet face detector", "BSD-3-Clause"],
        ["D-FINE-L / D-FINE-S", "Apache-2.0 *"],
        ["Tesseract + tur/eng data", "Apache-2.0"],
        ["OpenCV / ONNX Runtime", "Apache-2.0 / MIT"],
        ["Not used: Ultralytics YOLO", "AGPL-3.0"],
    ]
    d.table(s, rows, 0.6, 1.85, 5.6, [3.5, 2.1], size=15, row_h=0.5)
    d.bullets(
        s,
        [
            "Face detection only. No recognition, no identity features, no stored crops.",
            "No photo with an identifiable person or readable plate in the repo, README or slides.",
            "Uploads are processed in memory; only redacted pixels are written or returned.",
            "Blurring is best-effort, not a legal anonymisation guarantee. A person can still be "
            "recognisable from clothing, gait or context.",
            "Models fetched by script with pinned SHA-256; nothing committed.",
            "* Trained on Objects365: check its terms before commercial use.",
        ],
        6.6, 1.85, 6.3, 4.9, size=16,
    )  # fmt: skip

    # 13 ------------------------------------------------------------------ next
    s = d.slide("What is verified, and what comes next", "Status")
    d.text(s, "Measured here", 0.6, 1.85, 5.9, 0.4, size=20, bold=True, colour=ACCENT)
    d.bullets(
        s,
        [
            "Face and plate coverage on Open Images",
            "Counting and the taxi rule on Open Images streets",
            "Enhancement PSNR / SSIM on controlled damage",
            "Turkish OCR on rendered signs",
            "Per-stage latency on CPU",
        ],
        0.6, 2.4, 5.9, 3.5, size=17,
    )  # fmt: skip
    d.text(s, "Pending or next", 6.9, 1.85, 5.9, 0.4, size=20, bold=True, colour=RED)
    d.bullets(
        s,
        [
            "WIDER FACE recall for very small faces (Colab notebook ready)",
            "A trained, permissively licensed plate detector to replace the band",
            "OCR on real Turkish street photos with consent-safe ground truth",
            "SegFormer comparison for the composition heuristic",
            "A benchmark with real crowds, then density estimation",
        ],
        6.9, 2.4, 5.9, 3.5, size=17,
    )  # fmt: skip
    d.text(
        s, "Every number on these slides is read from reports/ when the deck is built.",
        0.6, 6.25, 12.3, 0.4, size=15, colour=MUTED,
    )  # fmt: skip

    path = OUT / "slides.pptx"
    d.prs.save(path)
    return path


def to_pdf(pptx: Path) -> Path | None:
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice is None:
        print("LibreOffice not found: slides.pdf not rebuilt")
        return None
    subprocess.run(
        [soffice, "--headless", "--convert-to", "pdf", "--outdir", str(pptx.parent), str(pptx)],
        check=True,
        capture_output=True,
        timeout=180,
    )
    return pptx.with_suffix(".pdf")


if __name__ == "__main__":
    deck = build()
    print(f"wrote {deck}")
    pdf = to_pdf(deck)
    if pdf:
        print(f"wrote {pdf}")

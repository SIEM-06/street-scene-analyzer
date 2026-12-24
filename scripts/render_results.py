#!/usr/bin/env python3
"""Turn the JSON reports into the Markdown results table.

Writes ``reports/RESULTS.md`` and, with ``--update-readme``, replaces the block between
``<!-- results:start -->`` and ``<!-- results:end -->`` in README.md with the same text.
A test compares the two, so the README cannot quote a number that is not in ``reports/``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

START, END = "<!-- results:start -->", "<!-- results:end -->"


def pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def render(reports: Path) -> str:
    def load(name: str) -> dict:
        return json.loads((reports / name).read_text(encoding="utf-8"))

    anon, counting, enhance = load("anonymisation_eval.json"), load("counting_eval.json"), None
    enhance, comp = load("enhancement_eval.json"), load("composition_eval.json")
    ocr, latency = load("ocr_eval.json"), load("latency.json")
    fast_total = load("latency_fast.json")["stages"]["total"]

    faces, plates = anon["faces"], anon["plates"]
    fc, pc = faces["configs"], plates["configs"]
    default, strict = (
        fc["tiles + head fallback (default)"],
        fc["strict (zoomed tiles, whole persons)"],
    )
    naive = fc["single pass, score>=0.9"]
    small = default["by_face_height"]["<24 px"]
    street = default["by_group"]["street"]
    band, heuristic = pc["band (default)"], pc["heuristic only"]
    now, before = counting["detectors"]["accurate"], counting["baseline_v0_2"]["test"]
    fast = counting["detectors"]["fast"]["test"]["overall"]
    test, hits = now["test"], now["ranges_on_test"]
    shared = now["test_shared_labels"]
    few, crowd = (test["person_by_crowd_size"][k] for k in ("1-3 people", "4-9 people"))
    taxi = counting["taxi"]
    eset_name = "coco_test" if "coco_test" in enhance else "samples"
    eset = enhance[eset_name]
    e = eset["by_degradation"]
    edata = (
        f"{eset['images']} held-out COCO val2017 photos, synthetic damage"
        if eset_name == "coco_test"
        else f"{eset['images']} sample photos, synthetic damage"
    )
    variants = ocr["test"]["variants"]
    engine = ocr["summary"]["engine"]
    base, best = variants["eng_only (frame+plates)"], variants[engine]
    skeleton = variants[f"{engine} + post:skeleton"]
    fuzzy = variants[f"{engine} + post:skeleton+fuzzy"]
    syn = comp["synthetic"]
    stages = latency["stages"]
    n_ocr = ocr["test"]["n"]

    def ssim_row(kind: str) -> str:
        return (
            f"{e[kind]['none']['ssim']:.3f} → {e[kind]['conditional']['ssim']:.3f} "
            f"(always-on: {e[kind]['always']['ssim']:.3f})"
        )

    rows = [
        ("**Face anonymisation**, default mode", "faces with ≥ 80% of the box redacted",
         f"**{pct(default['overall']['recall'])}**",
         f"{faces['faces_scored']} faces, Open Images V7 val", "anonymisation_eval.json"),
        ("… `--strict`", "same",
         f"{pct(strict['overall']['recall'])} (redacts {pct(strict['mean_redacted_area'])} of the image vs {pct(default['mean_redacted_area'])})",
         "same", "anonymisation_eval.json"),
        ("… detector at its stock threshold (0.9), one pass", "same",
         f"{pct(naive['overall']['recall'])}", "same", "anonymisation_eval.json"),
        ("… street-context images only, default mode", "same",
         f"{pct(street['recall'])}", f"{street['n']} faces", "anonymisation_eval.json"),
        ("… faces under 24 px tall, default mode", "same",
         f"{pct(small['recall'])}", f"only {small['n']} faces: weak evidence",
         "anonymisation_eval.json"),
        ("… small faces on WIDER FACE", "same", "**pending**",
         "dataset host blocked; `notebooks/colab_benchmarks.ipynb`", "not yet"),
        ("**Plate anonymisation**, vehicle band (default)", "plates with ≥ 80% of the box redacted",
         f"**{pct(band['overall']['recall'])}** (redacts {pct(band['mean_redacted_area'])} of these close-up images)",
         f"{plates['plates_scored']} plates, Open Images V7 val", "anonymisation_eval.json"),
        ("… classical plate detector only", "same",
         f"{pct(heuristic['overall']['recall'])} (redacts {pct(heuristic['mean_redacted_area'])})",
         "same", "anonymisation_eval.json"),
        ("**Counting**, 16 labels, D-FINE-L", "exact count per photo and label",
         f"**{pct(test['overall']['exact'])}** (±1: {pct(test['overall']['within1'])}, average miscount {test['overall']['mae']:.2f})",
         f"{counting['images']['test']} Open Images V7 street photos (test half)", "counting_eval.json"),
        ("… the 7 labels that v0.2 knew", "average miscount per photo and label",
         f"{shared['mae']:.2f} (v0.2, YOLOX-l: {before['overall']['mae']:.2f}); exact {pct(shared['exact'])} (v0.2: {pct(before['overall']['exact'])})",
         "same", "counting_eval.json"),
        ("… people", "people miscounted per photo",
         f"{few['mae']:.1f} when 1 to 3 are there, {crowd['mae']:.1f} when 4 to 9 are there",
         f"{few['n']} and {crowd['n']} photos", "counting_eval.json"),
        ("… range on the card", f"true count inside the range (target {pct(counting['range_target'], 0)})",
         f"**{pct(hits['all']['hit'])}**, on average {hits['all']['mean_width']:.1f} wide",
         f"{hits['all']['n']} counts, same photos", "counting_eval.json"),
        ("… `--fast` (D-FINE-S)", "exact count per photo and label",
         f"{pct(fast['exact'])} (±1: {pct(fast['within1'])}, average miscount {fast['mae']:.2f})", "same", "counting_eval.json"),
        ("**Taxi** colour rule, Turkish streets", "precision / recall",
         f"**{pct(taxi['turkey']['precision'], 0)} / {pct(taxi['turkey']['recall'], 0)}**",
         f"{taxi['turkey']['taxis']} taxis among {taxi['turkey']['taxis'] + taxi['turkey']['other_cars']} cars in {counting['images']['turkey']} photos", "counting_eval.json"),
        ("… streets worldwide, where taxis come in any colour", "same",
         f"{pct(taxi['test']['precision'], 0)} / {pct(taxi['test']['recall'], 0)}",
         f"{taxi['test']['taxis']} taxis among {taxi['test']['taxis'] + taxi['test']['other_cars']} cars", "counting_eval.json"),
        ("**Enhancement**, haze", "SSIM before → after", ssim_row("haze"), edata,
         "enhancement_eval.json"),
        ("… low light", "same", ssim_row("low_light"), "same", "enhancement_eval.json"),
        ("… noise (σ = 15)", "same", ssim_row("noise"), "same", "enhancement_eval.json"),
        ("… undamaged photos", "photos left bit-identical",
         f"{e['clean']['images_left_untouched']} of {eset['images']} (always-on SSIM: {e['clean']['always']['ssim']:.3f})",
         "same", "enhancement_eval.json"),
        ("**Sign OCR**, Turkish + English model", "character error rate",
         f"**{best['all']['cer']:.3f}** (English model only: {base['all']['cer']:.3f})",
         f"{n_ocr} rendered Turkish signs (not photos)", "ocr_eval.json"),
        ("… by damage level", "CER",
         f"clean {best['level:clean']['cer']:.3f}, mild {best['level:mild']['cer']:.3f}, hard {best['level:hard']['cer']:.3f}",
         "same", "ocr_eval.json"),
        ("… ç ğ ı İ ö ş ü", "letters reproduced correctly",
         f"{pct(best['all']['turkish_letter_accuracy'])} (English model only: {pct(base['all']['turkish_letter_accuracy'])})",
         "same", "ocr_eval.json"),
        ("… lexicon post-correction", "CER, none → exact-skeleton → +fuzzy",
         f"{best['all']['cer']:.3f} → {skeleton['all']['cer']:.3f} → {fuzzy['all']['cer']:.3f} "
         f"(pipeline default: `{ocr['pipeline_defaults']['post_correct']}`)",
         "same", "ocr_eval.json"),
        ("**Scene composition** heuristic", "mean abs. error of sky / vegetation fraction",
         f"{pct(syn['sky_fraction_mae'])} / {pct(syn['vegetation_fraction_mae'])}",
         f"{syn['scenes']} *drawn* scenes: a sanity check, not validation",
         "composition_eval.json"),
        ("… against SegFormer on real photos", "agreement", "**pending**",
         "Hugging Face blocked; `notebooks/colab_segformer_composition.ipynb`", "not yet"),
        ("**Latency**, full pipeline, CPU only (run pinned to 2 cores)", "mean / p95 per image",
         f"{stages['total']['mean_ms'] / 1000:.2f} s / {stages['total']['p95_ms'] / 1000:.2f} s "
         f"(OCR {stages['ocr']['mean_ms'] / 1000:.2f} s, anonymise {stages['anonymise']['mean_ms'] / 1000:.2f} s); `--fast`: {fast_total['mean_ms'] / 1000:.2f} s",
         f"{latency['images']} sample photos x {latency['repeat']}, {latency['mean_megapixels']:.2f} MP",
         "latency.json"),
    ]  # fmt: skip
    lines = [
        "| What | Metric | Result | Evaluated on | Report |",
        "|---|---|---|---|---|",
    ]
    for what, metric, result, data, report in rows:
        link = f"[`{report}`](reports/{report})" if report.endswith(".json") else report
        lines.append(f"| {what} | {metric} | {result} | {data} | {link} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    parser.add_argument("--update-readme", action="store_true")
    args = parser.parse_args()
    table = render(args.reports)
    (args.reports / "RESULTS.md").write_text(
        "# Results\n\nGenerated by `scripts/render_results.py` from the JSON files in this "
        "directory. Links are relative to the repository root.\n\n" + table,
        encoding="utf-8",
    )
    print(table)
    if args.update_readme:
        text = args.readme.read_text(encoding="utf-8")
        head, rest = text.split(START, 1)
        _, tail = rest.split(END, 1)
        args.readme.write_text(f"{head}{START}\n{table}{END}{tail}", encoding="utf-8")
        print(f"updated {args.readme}")


if __name__ == "__main__":
    main()

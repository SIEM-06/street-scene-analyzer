#!/usr/bin/env python3
"""Evaluate Turkish sign OCR on rendered signs with exact ground truth.

IMPORTANT: these are *rendered* signs (clean vector fonts on a textured wall, with
synthetic perspective, blur, noise and JPEG damage). Real street photographs are harder.
The numbers say how the OCR stack handles Turkish characters under controlled damage; they
are not a claim about accuracy on real photos.

Protocol
--------
* Two disjoint seeds: a small *dev* set used to choose the engine configuration, and a
  *test* set that is only scored. Both are written to the report.
* The latency figures are measured with four images in flight at once, so they are an
  upper bound for a single image on an idle machine.
* Half of the phrases use words from the bundled lexicon, half use held-out words
  (surnames, trades) that are checked to be absent from it. Post-correction can only help
  the first group, so the two are reported separately.
* Metrics: micro-averaged CER, word accuracy and per-letter accuracy for ç ğ ı İ ö ş ü.

Usage: python scripts/eval_ocr.py [--n-test 300] [--n-dev 90]
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from street_scene.config import OcrConfig
from street_scene.metrics import char_class_accuracy, corpus_cer, word_accuracy
from street_scene.ocr_engine import TesseractEngine, tesseract_available
from street_scene.synth import LEVELS, available_fonts, render_sign
from street_scene.textnorm import default_corrector, tr_lower, tr_upper

IN_LEXICON_PHRASES = [
    "İstiklal Caddesi", "Çıkış", "Giriş", "Dikkat", "Otopark", "Eczane", "Beşiktaş İskelesi",
    "Üsküdar", "Kadıköy Belediyesi", "Boğaziçi Köprüsü", "Yaya Bölgesi", "Otobüs Durağı",
    "Şişli", "Bağdat Caddesi", "Atatürk Bulvarı", "Kapalıçarşı", "Mısır Çarşısı",
    "Galata Kulesi", "Topkapı Sarayı", "Taksim Meydanı", "Çay Bahçesi", "Sağlık Ocağı",
    "Polis Karakolu", "Park Yasaktır", "Girilmez", "Hız Sınırı", "Okul Bölgesi", "Yavaş",
    "Büyük Çarşı", "Küçük Sokak", "Yeşil Vadi Yolu", "Gümüş Sokağı", "Çınar Sokağı",
    "Ihlamur Yokuşu", "Lale Çıkmazı", "Menekşe Sokak", "Cumhuriyet Meydanı",
    "Barbaros Bulvarı", "Fevzi Çakmak Caddesi", "Mimar Sinan Köprüsü", "Yıldız Parkı",
    "Eminönü İskelesi", "Karaköy", "Ortaköy Camii", "Sultanahmet", "Dolmabahçe Sarayı",
    "Ümraniye", "Çekmeköy", "Küçükçekmece", "Büyükçekmece", "Gaziosmanpaşa", "Bahçelievler",
    "Eyüpsultan", "Kağıthane", "Sarıyer", "Zeytinburnu", "Güngören", "Bakırköy", "Ataşehir",
    "Şanlıurfa", "Eskişehir", "Diyarbakır", "Çanakkale", "Tekirdağ", "Kırklareli", "Muğla",
    "Iğdır", "Ağrı", "Niğde", "Nevşehir", "Gümüşhane", "Kütahya", "Uşak", "Düzce",
    "Satılık", "Kiralık", "Açık", "Kapalı", "Ücretsiz Otopark", "Acil Servis", "Danışma",
    "Öğrenci Servisi", "İnşaat Çalışması Var", "Sağa Dönüş Yasak", "Tek Yön",
    "Metrobüs Durağı", "Tramvay İstasyonu", "Şehir Merkezi", "Havalimanı", "İtfaiye",
    "Kütüphane", "Müze Girişi", "Bisiklet Yolu", "Güvenlik Kamerası",
]  # fmt: skip

HELD_OUT_PHRASES = [
    "Öztürk Ticaret", "Çağlayan Mobilya", "Güneş Pastanesi", "Şahin Otomotiv", "Doğan Emlak",
    "Yılmaz Döner", "Koç Köfteci", "Çelik Börekçi", "Gökhan Sütçü", "Işık Balıkçı",
    "Ünlü Tatlıcı", "Türkoğlu Nalbur", "Kılıç Züccaciye", "Ağaoğlu Yapı", "Şengül Hanım",
    "Gülşen Çeyiz", "Çiğdem Butik", "İpek Kumaş", "Ömer Usta", "Ümit Elektrik",
    "Nilüfer Düğün Salonu", "Müjde Tuğba", "Çağrı Bilişim", "Büşra Gözlük", "İbrahim Şükrü",
    "Gökçe Irmak", "Özgür Yazılım", "Kuyumcu Şükrü", "Dönerci Hacı", "Çorbacı Ağabey",
    "Ayakkabı Tamircisi", "Gözlükçü", "Sucuk Ekmek", "Künefe Dondurma", "Mantı Gözleme",
    "Kuruyemiş Lokum", "Pide Lahmacun", "İskender Kebap", "Şırdan Kokoreç", "Çiğ Köfte",
    "Oto Yıkama", "Halı Yıkama", "Çilingir Anahtarcı", "Fotoğrafçı Stüdyo", "Düğün Davetiye",
    "Tüp Bayii", "Yağ Değişimi", "Lastikçi Rot Balans", "Hırdavat Boya", "Sürücü Kursu",
]  # fmt: skip


def held_out_words_are_held_out() -> list[str]:
    """Return held-out words that are (wrongly) present in the lexicon."""
    corrector = default_corrector()
    leaked = []
    for phrase in HELD_OUT_PHRASES:
        for word in phrase.split():
            if tr_lower(word) in corrector._lexicon:
                leaked.append(word)
    return leaked


def build_set(seed: int, n: int) -> list[dict]:
    """Deterministic list of {text, split, level, image}."""
    rng = np.random.default_rng(seed)
    items = []
    for i in range(n):
        split = "in_lexicon" if i % 2 == 0 else "held_out"
        pool = IN_LEXICON_PHRASES if split == "in_lexicon" else HELD_OUT_PHRASES
        phrase = pool[int(rng.integers(len(pool)))]
        if rng.random() < 0.7:
            phrase = tr_upper(phrase)
        words = phrase.split()
        if len(words) >= 3 and rng.random() < 0.5:
            cut = len(words) // 2
            phrase = " ".join(words[:cut]) + "\n" + " ".join(words[cut:])
        level = LEVELS[i % len(LEVELS)]
        items.append(
            {
                "text": phrase.replace("\n", " "),
                "split": split,
                "level": level,
                "image": render_sign(phrase, rng, level),
            }
        )
    return items


def read_all(engine: TesseractEngine, items: list[dict]) -> tuple[list[str], float]:
    """OCR every item (4 worker threads; tesseract runs as a subprocess).

    Returns the joined text per image and the mean single-image latency in seconds.
    """

    def one(item: dict) -> tuple[str, float]:
        start = time.perf_counter()
        text = " ".join(line.text for line in engine.read(item["image"]))
        return text, time.perf_counter() - start

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(one, items))
    return [text for text, _ in results], float(np.mean([seconds for _, seconds in results]))


def score(items: list[dict], outputs: list[str]) -> dict:
    def block(selected: list[int]) -> dict:
        pairs = [(items[i]["text"], outputs[i]) for i in selected]
        letters = char_class_accuracy(pairs)
        return {
            "n": len(pairs),
            "cer": round(corpus_cer(pairs), 4),
            "word_accuracy": round(word_accuracy(pairs), 4),
            "exact_match": round(sum(r == h for r, h in pairs) / max(1, len(pairs)), 4),
            "turkish_letter_accuracy": round(letters["all"]["accuracy"], 4),
            "turkish_letters": {
                k: {"n": v["n"], "accuracy": round(v["accuracy"], 4)}
                for k, v in letters.items()
                if k != "all"
            },
        }

    everything = list(range(len(items)))
    result = {"all": block(everything)}
    for level in LEVELS:
        result[f"level:{level}"] = block([i for i in everything if items[i]["level"] == level])
    for split in ("in_lexicon", "held_out"):
        result[f"split:{split}"] = block([i for i in everything if items[i]["split"] == split])
    return result


ENGINE_VARIANTS = {
    "eng_only (frame+plates)": {"languages": "eng"},
    "tur+eng frame only": {"max_plates": 0},
    "tur+eng plates only": {"passes": ()},
    "tur+eng frame+plates": {},
    "tur+eng frame+plates+refine": {"refine": True},
}
BASELINE = "eng_only (frame+plates)"
TIE_MARGIN = 0.01  # dev CER differences below this are treated as ties; the faster wins


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--n-dev", type=int, default=90)
    parser.add_argument("--n-test", type=int, default=300)
    parser.add_argument("--dev-seed", type=int, default=101)
    parser.add_argument("--test-seed", type=int, default=202)
    parser.add_argument("--out", type=Path, default=Path("reports/ocr_eval.json"))
    args = parser.parse_args()

    if not tesseract_available("tur+eng"):
        raise SystemExit("tesseract with the 'tur' and 'eng' language packs is required")
    leaked = held_out_words_are_held_out()
    if leaked:
        raise SystemExit(f"held-out words found in the lexicon: {leaked}")

    correctors = {
        "skeleton": default_corrector(fuzzy=False),
        "skeleton+fuzzy": default_corrector(fuzzy=True),
    }
    report: dict = {
        "note": "Rendered signs, not real photographs. See the script docstring.",
        "fonts": [Path(f).name for f in available_fonts()],
        "lexicon_words": len(correctors["skeleton"]),
        "pipeline_defaults": {
            "post_correct": OcrConfig().post_correct,
            "min_confidence": OcrConfig().min_confidence,
        },
        "dev": {"seed": args.dev_seed, "n": args.n_dev, "variants": {}},
        "test": {"seed": args.test_seed, "n": args.n_test, "variants": {}},
    }

    dev = build_set(args.dev_seed, args.n_dev)
    candidates: list[tuple[str, float, float]] = []
    dev_outputs: dict[str, list[str]] = {}
    for name, kwargs in ENGINE_VARIANTS.items():
        dev_outputs[name], seconds = read_all(TesseractEngine(**kwargs), dev)
        scored = score(dev, dev_outputs[name])["all"]
        report["dev"]["variants"][name] = {
            "cer": scored["cer"],
            "word_accuracy": scored["word_accuracy"],
            "seconds_per_image": round(seconds, 3),
        }
        print(
            f"dev  {name:<28} CER {scored['cer']:.3f}  words {scored['word_accuracy']:.3f}  "
            f"{seconds:.2f} s/img"
        )
        if name != BASELINE:
            candidates.append((name, scored["cer"], seconds))
    best_cer = min(c[1] for c in candidates)
    best_name = min((c for c in candidates if c[1] <= best_cer + TIE_MARGIN), key=lambda c: c[2])[0]
    report["dev"]["selected_engine"] = best_name
    report["dev"]["selection_rule"] = (
        f"lowest dev CER; variants within {TIE_MARGIN} CER are ties and the faster one wins"
    )

    # post-correction is chosen on dev as well: it must lower CER to be switched on
    dev_post = {"off": score(dev, dev_outputs[best_name])["all"]["cer"]}
    for mode, corrector in correctors.items():
        fixed = [corrector.correct(text) for text in dev_outputs[best_name]]
        dev_post[mode] = score(dev, fixed)["all"]["cer"]
    best_post = min(dev_post, key=lambda mode: (dev_post[mode], mode != "off"))
    report["dev"]["post_correction_cer"] = dev_post
    report["dev"]["selected_post_correction"] = best_post
    print(f"dev  post-correction CER {dev_post} -> {best_post}")

    test = build_set(args.test_seed, args.n_test)
    for name in (BASELINE, best_name):
        outputs, seconds = read_all(TesseractEngine(**ENGINE_VARIANTS[name]), test)
        entry = score(test, outputs)
        entry["seconds_per_image"] = round(seconds, 3)
        report["test"]["variants"][name] = entry
        print(f"test {name:<40} CER {entry['all']['cer']:.3f}")
        for mode, corrector in correctors.items():
            corrected = [corrector.correct(text) for text in outputs]
            fixed = score(test, corrected)
            fixed["changed_outputs"] = sum(a != b for a, b in zip(outputs, corrected, strict=True))
            label = f"{name} + post:{mode}"
            report["test"]["variants"][label] = fixed
            print(f"test {label:<40} CER {fixed['all']['cer']:.3f}")
        if name == best_name:
            fuzzy = [correctors["skeleton+fuzzy"].correct(text) for text in outputs]
            report["examples"] = [
                {"reference": item["text"], "level": item["level"], "ocr": raw}
                for item, raw in zip(test[:10], outputs[:10], strict=True)
            ]
            report["fuzzy_rule_changes"] = [
                {"reference": item["text"], "ocr": raw, "fuzzy": fix}
                for item, raw, fix in zip(test, outputs, fuzzy, strict=True)
                if raw != fix
            ][:12]

    report["summary"] = {
        "engine": best_name,
        "post_correction_selected_on_dev": best_post,
        "pipeline_default_matches_selection": best_post == OcrConfig().post_correct,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

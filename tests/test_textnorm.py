import pytest

from street_scene.textnorm import (
    TurkishCorrector,
    default_corrector,
    skeleton,
    tr_lower,
    tr_upper,
)


def test_turkish_case_rules():
    assert tr_upper("istiklal ışık") == "İSTİKLAL IŞIK"
    assert tr_lower("İSTİKLAL IŞIK") == "istiklal ışık"
    assert tr_lower(tr_upper("çğıöşü")) == "çğıöşü"


def test_skeleton_merges_diacritics_and_both_i():
    assert skeleton("ÇIKIŞ") == skeleton("cikis") == "cikis"
    assert skeleton("İstiklal") == skeleton("ISTIKLAL") == "istiklal"


@pytest.mark.parametrize(
    ("ocr", "expected"),
    [
        ("ISTIKLAL CADDESI", "İSTİKLAL CADDESİ"),
        ("CIKIS", "ÇIKIŞ"),
        ("Besiktas", "Beşiktaş"),
        ("uskudar", "üsküdar"),
        ("KADIKOY-BELEDIYESI 34", "KADIKÖY-BELEDİYESİ 34"),
    ],
)
def test_default_corrector_restores_diacritics_and_keeps_case(ocr, expected):
    assert default_corrector().correct(ocr) == expected
    assert default_corrector(fuzzy=True).correct(ocr) == expected


def test_corrector_leaves_unknown_short_and_correct_words_alone():
    corrector = default_corrector()
    assert corrector.correct("XQZWV") == "XQZWV"  # not near any lexicon word
    assert corrector.correct("AB") == "AB"  # too short
    assert corrector.correct("ÇIKIŞ") == "ÇIKIŞ"  # already right
    assert corrector.correct("KITSILANO BEACH") == "KITSILANO BEACH"  # foreign words survive


def test_corrector_refuses_ambiguous_skeletons():
    corrector = TurkishCorrector(["açı", "acı", "kışla"])
    assert corrector.correct("aci") == "aci"  # two candidates -> no guess
    assert corrector.correct("kisla") == "kışla"


def test_one_edit_rule_only_for_longer_words():
    corrector = TurkishCorrector(["caddesi", "çay"])
    assert corrector.correct("CADDES1") == "CADDES1"  # digits: not a pure word, untouched
    assert corrector.correct("CADDFSI") == "CADDESİ"
    assert corrector.correct("CAV") == "CAV"  # too short for the fuzzy rule
    strict = TurkishCorrector(["caddesi"], fuzzy=False)
    assert strict.correct("CADDFSI") == "CADDFSI" and strict.correct("CADDESI") == "CADDESİ"


def test_fuzzy_rule_can_damage_correct_words_which_is_why_it_is_off():
    assert default_corrector(fuzzy=True).correct("SUCUK EKMEK") == "KÜÇÜK EKMEK"
    assert default_corrector().correct("SUCUK EKMEK") == "SUCUK EKMEK"

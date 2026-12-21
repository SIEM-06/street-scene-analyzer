import numpy as np
import pytest

from street_scene import metrics
from street_scene.types import Box


def test_box_geometry():
    a, b = Box(0, 0, 10, 10), Box(5, 5, 15, 15)
    assert a.area == 100
    assert a.intersection(b) == 25
    assert a.iou(b) == pytest.approx(25 / 175)
    assert a.center == (5, 5)
    assert Box(0, 0, 10, 10).expand(0.5) == Box(-5, -5, 15, 15)
    assert Box(-5, -5, 50, 50).clip(20, 10) == Box(0, 0, 20, 10)
    assert Box(1.2, 1.7, 3.1, 4.0).to_int() == (1, 1, 4, 4)
    assert Box(3, 3, 2, 2).area == 0


def test_psnr_identity_and_known_value():
    image = np.full((8, 8, 3), 100, np.uint8)
    assert metrics.psnr(image, image) == float("inf")
    assert metrics.psnr(image, image + 10) == pytest.approx(10 * np.log10(255**2 / 100))


def test_ssim_matches_scikit_image():
    skimage = pytest.importorskip("skimage.metrics")
    rng = np.random.default_rng(0)
    a = rng.integers(0, 256, (96, 128), dtype=np.uint8)
    b = np.clip(a.astype(int) + rng.normal(0, 25, a.shape), 0, 255).astype(np.uint8)
    reference = skimage.structural_similarity(
        a, b, gaussian_weights=True, sigma=1.5, use_sample_covariance=False, data_range=255
    )
    assert metrics.ssim(a, b) == pytest.approx(reference, abs=0.01)
    assert metrics.ssim(a, a) == pytest.approx(1.0)


def test_cer_and_word_accuracy():
    assert metrics.cer("ÇIKIŞ", "ÇIKIŞ") == 0
    assert metrics.cer("ÇIKIŞ", "CIKIS") == pytest.approx(2 / 5)
    assert metrics.cer("", "") == 0
    assert metrics.cer("", "x") == 1
    assert metrics.edit_distance("kitten", "sitting") == 3
    pairs = [("İSTİKLAL CADDESİ", "ISTIKLAL CADDESİ"), ("GİRİŞ", "GİRİŞ")]
    assert metrics.word_accuracy(pairs) == pytest.approx(2 / 3)
    assert metrics.corpus_cer(pairs) == pytest.approx(2 / 21)


def test_turkish_letter_accuracy_counts_only_turkish_letters():
    result = metrics.char_class_accuracy([("ŞİŞLİ ÇIKIŞ", "SİŞLİ ÇIKIS")])
    assert result["Ş"] == {"n": 3, "accuracy": pytest.approx(1 / 3)}
    assert result["İ"]["accuracy"] == 1.0
    assert result["Ç"]["accuracy"] == 1.0
    assert "A" not in result
    assert result["all"]["n"] == 6  # Ş İ Ş İ Ç Ş ("I" is not Turkish-specific)


def test_coverage_and_mask():
    mask = metrics.boxes_to_mask([Box(0, 0, 10, 10)], 20, 20)
    assert mask.sum() == 100
    assert metrics.coverage(Box(0, 0, 10, 10), mask) == 1.0
    assert metrics.coverage(Box(5, 0, 15, 10), mask) == pytest.approx(0.5)
    assert metrics.coverage(Box(30, 30, 40, 40), mask) == 0.0

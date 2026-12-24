from __future__ import annotations

import numpy as np

from street_scene.config import CountConfig
from street_scene.count_ranges import COVERAGE, MIN_PHOTOS, _learned, count_range, fit_ranges


def test_ranges_cover_the_promised_share_of_photos():
    rng = np.random.default_rng(0)
    true = rng.integers(0, 8, 4000)
    predicted = np.maximum(0, true - rng.binomial(3, 0.4, 4000))  # misses, never invents
    ranges = fit_ranges(predicted[:2000], true[:2000])
    held_out = [
        ranges[p][0] <= t <= ranges[p][1]
        for p, t in zip(predicted[2000:], true[2000:], strict=True)
        if p < len(ranges)
    ]
    assert np.mean(held_out) >= COVERAGE - 0.03
    assert all(low <= n <= high for n, (low, high) in enumerate(ranges))
    assert ranges[3][1] > 3  # an under-counting detector gets room upwards


def test_ranges_stop_where_the_evidence_stops():
    predicted = np.repeat([0, 1, 2, 30], [MIN_PHOTOS, MIN_PHOTOS, MIN_PHOTOS, 3])
    ranges = fit_ranges(predicted, predicted)
    assert 3 <= len(ranges) < 10
    assert ranges[1] == [1, 1]


def test_shipped_ranges_match_the_thresholds_in_use():
    cfg = CountConfig()
    for detector, classes in _learned()["detectors"].items():
        assert set(classes) <= set(cfg.classes)
        for label in ("person", "car", "bus", "truck", "bicycle", "traffic sign"):
            assert count_range(detector, label, cfg.threshold(label), 1) is not None
        for label in classes:
            assert count_range(detector, label, cfg.threshold(label) + 0.01, 1) is None
            assert count_range(detector, label, cfg.threshold(label), 500) is None
    assert count_range("accurate", "wheelchair", 0.5, 1) is None

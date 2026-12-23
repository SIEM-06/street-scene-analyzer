"""How far off can a count be? Ranges learned from photos whose true counts are known.

A detector that reports 12 people has usually missed some, one that reports 2 is usually
right. ``scripts/eval_counting.py`` looks at every dev photo where the detector reported
about ``n`` objects, records how many there really were, and keeps the band that held the
true number in 80% of those photos. The test half then checks the promise.
"""

from __future__ import annotations

import json
from functools import cache
from importlib import resources

import numpy as np

COVERAGE = 0.8
MIN_PHOTOS = 25
MAX_POOL = 4


def fit_ranges(predicted: np.ndarray, true: np.ndarray) -> list[list[int]]:
    """Range per predicted count 0, 1, 2, ..., from pairs of predicted and true counts.

    Large counts are rare, so photos with a neighbouring count are pooled until
    ``MIN_PHOTOS`` are available. The list ends at the first count for which even
    ``MAX_POOL`` neighbours on each side are not enough: no evidence, no range.
    """
    tail = (1 - COVERAGE) / 2
    out: list[list[int]] = []
    while True:
        n = len(out)
        pools = (np.abs(predicted - n) <= width for width in range(MAX_POOL + 1))
        pool = next((p for p in pools if p.sum() >= MIN_PHOTOS), None)
        if pool is None:
            return out
        miss = (true - predicted)[pool]
        low = n + int(np.quantile(miss, tail, method="lower"))
        high = n + int(np.quantile(miss, 1 - tail, method="higher"))
        out.append([max(0, min(low, n)), max(high, n)])


@cache
def _learned() -> dict:
    path = resources.files("street_scene") / "data" / "count_ranges.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"detectors": {}}


def count_range(detector: str, label: str, threshold: float, count: int) -> tuple[int, int] | None:
    """Likely true count, or None without evidence for this setting and count."""
    entry = _learned()["detectors"].get(detector, {}).get(label)
    if entry is None or entry["threshold"] != threshold or count >= len(entry["ranges"]):
        return None
    low, high = entry["ranges"][count]
    return low, high

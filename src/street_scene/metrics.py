"""Evaluation metrics implemented without heavy dependencies."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import cv2
import numpy as np

from street_scene.types import Box

TURKISH_LETTERS = "çğıİöşüÇĞÖŞÜ"


def psnr(reference: np.ndarray, test: np.ndarray) -> float:
    """Peak signal-to-noise ratio in dB for uint8 images (inf when identical)."""
    mse = float(np.mean((reference.astype(np.float64) - test.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else float(10.0 * np.log10(255.0**2 / mse))


def ssim(reference: np.ndarray, test: np.ndarray) -> float:
    """Structural similarity on luma (Wang et al. 2004: 11x11 Gaussian window, sigma 1.5)."""

    def to_gray(image: np.ndarray) -> np.ndarray:
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image.astype(np.float64)

    x, y = to_gray(reference), to_gray(test)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2

    def blur(a: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(a, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT)

    mu_x, mu_y = blur(x), blur(y)
    var_x = blur(x * x) - mu_x**2
    var_y = blur(y * y) - mu_y**2
    cov = blur(x * y) - mu_x * mu_y
    score = ((2 * mu_x * mu_y + c1) * (2 * cov + c2)) / (
        (mu_x**2 + mu_y**2 + c1) * (var_x + var_y + c2)
    )
    return float(score[5:-5, 5:-5].mean())


def edit_ops(reference: Sequence, hypothesis: Sequence) -> list[tuple[str, int, int]]:
    """Levenshtein alignment as a list of (op, ref_index, hyp_index).

    ``op`` is one of ``"ok"``, ``"sub"``, ``"del"`` (reference item missing from the
    hypothesis) or ``"ins"``. Indices are -1 where they do not apply.
    """
    n, m = len(reference), len(hypothesis)
    dist = np.zeros((n + 1, m + 1), dtype=np.int32)
    dist[:, 0] = np.arange(n + 1)
    dist[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if reference[i - 1] == hypothesis[j - 1] else 1
            dist[i, j] = min(dist[i - 1, j] + 1, dist[i, j - 1] + 1, dist[i - 1, j - 1] + cost)
    ops: list[tuple[str, int, int]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if (
            i > 0
            and j > 0
            and reference[i - 1] == hypothesis[j - 1]
            and (dist[i, j] == dist[i - 1, j - 1])
        ):
            ops.append(("ok", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and j > 0 and dist[i, j] == dist[i - 1, j - 1] + 1:
            ops.append(("sub", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and dist[i, j] == dist[i - 1, j] + 1:
            ops.append(("del", i - 1, -1))
            i -= 1
        else:
            ops.append(("ins", -1, j - 1))
            j -= 1
    ops.reverse()
    return ops


def edit_distance(reference: Sequence, hypothesis: Sequence) -> int:
    return sum(1 for op, _, _ in edit_ops(reference, hypothesis) if op != "ok")


def cer(reference: str, hypothesis: str) -> float:
    """Character error rate: edit distance divided by the reference length."""
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return edit_distance(reference, hypothesis) / len(reference)


def corpus_cer(pairs: Iterable[tuple[str, str]]) -> float:
    """Micro-averaged CER over (reference, hypothesis) pairs."""
    errors = length = 0
    for reference, hypothesis in pairs:
        errors += edit_distance(reference, hypothesis)
        length += len(reference)
    return errors / length if length else 0.0


def word_accuracy(pairs: Iterable[tuple[str, str]]) -> float:
    """Share of reference words reproduced exactly (word-level alignment)."""
    correct = total = 0
    for reference, hypothesis in pairs:
        ref_words, hyp_words = reference.split(), hypothesis.split()
        total += len(ref_words)
        correct += sum(1 for op, _, _ in edit_ops(ref_words, hyp_words) if op == "ok")
    return correct / total if total else 0.0


def char_class_accuracy(
    pairs: Iterable[tuple[str, str]], letters: str = TURKISH_LETTERS
) -> dict[str, dict[str, float]]:
    """Per-letter recall for a set of letters: how often each survives recognition intact."""
    seen: dict[str, int] = dict.fromkeys(letters, 0)
    kept: dict[str, int] = dict.fromkeys(letters, 0)
    for reference, hypothesis in pairs:
        for op, i, _ in edit_ops(reference, hypothesis):
            if i >= 0 and reference[i] in seen:
                seen[reference[i]] += 1
                kept[reference[i]] += op == "ok"
    result = {
        ch: {"n": seen[ch], "accuracy": kept[ch] / seen[ch]} for ch in letters if seen[ch] > 0
    }
    total, total_kept = sum(seen.values()), sum(kept.values())
    result["all"] = {"n": total, "accuracy": total_kept / total if total else 0.0}
    return result


def coverage(box: Box, mask: np.ndarray) -> float:
    """Fraction of ``box`` covered by a boolean mask (the anonymisation recall criterion)."""
    h, w = mask.shape[:2]
    x1, y1, x2, y2 = box.clip(w, h).to_int()
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return float(mask[y1:y2, x1:x2].mean())


def boxes_to_mask(boxes: Iterable[Box], width: int, height: int) -> np.ndarray:
    """Boolean mask that is true inside any of the boxes."""
    mask = np.zeros((height, width), dtype=bool)
    for box in boxes:
        x1, y1, x2, y2 = box.clip(width, height).to_int()
        mask[y1:y2, x1:x2] = True
    return mask

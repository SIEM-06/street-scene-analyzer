"""Colour-and-position heuristic for rough scene composition.

This is *not* semantic segmentation. It answers two coarse questions with classical image
processing: how much of the frame is open sky, and how much is green vegetation. Known
failure modes: white, blue or sunlit beige walls touching the top edge count as sky; green cars,
signs and awnings count as vegetation; trees without leaves, night scenes and heavy shadows are
missed. See ``notebooks/colab_segformer_composition.ipynb`` for the learned alternative.
"""

from __future__ import annotations

import cv2
import numpy as np

METHOD = "colour-position heuristic (not semantic segmentation)"


def sky_mask(image: np.ndarray) -> np.ndarray:
    """Smooth blue, pale or sunset-coloured regions that are connected to the top edge."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1] / 255.0, hsv[..., 2] / 255.0
    blue = (hue >= 90) & (hue <= 135) & (sat > 0.12) & (val > 0.35)
    pale = (val > 0.72) & (sat < 0.16)
    sunset = (hue <= 36) & (val > 0.6)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    grad = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    smooth = cv2.blur(grad, (5, 5)) < 22.0
    candidate = ((blue | pale | sunset) & smooth).astype(np.uint8)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels = cv2.connectedComponents(candidate, connectivity=8)
    if count <= 1:
        return np.zeros(candidate.shape, dtype=bool)
    top_labels = np.unique(labels[:2])
    top_labels = top_labels[top_labels != 0]
    return np.isin(labels, top_labels)


def vegetation_mask(image: np.ndarray) -> np.ndarray:
    """Green pixels: excess-green index plus a hue/saturation gate."""
    data = image.astype(np.float32)
    total = data.sum(axis=2) + 1e-6
    b, g, r = data[..., 0] / total, data[..., 1] / total, data[..., 2] / total
    excess_green = 2 * g - r - b
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1] / 255.0, hsv[..., 2] / 255.0
    mask = (excess_green > 0.05) & (hue >= 28) & (hue <= 90) & (sat > 0.18) & (val > 0.12)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return mask.astype(bool)


def composition(image: np.ndarray, work_width: int = 320) -> dict[str, object]:
    """Return sky / vegetation / other fractions (they sum to 1)."""
    h, w = image.shape[:2]
    if w > work_width:
        image = cv2.resize(
            image, (work_width, max(1, round(h * work_width / w))), interpolation=cv2.INTER_AREA
        )
    sky = sky_mask(image)
    vegetation = vegetation_mask(image) & ~sky
    sky_fraction = float(sky.mean())
    vegetation_fraction = float(vegetation.mean())
    return {
        "method": METHOD,
        "sky_fraction": round(sky_fraction, 4),
        "vegetation_fraction": round(vegetation_fraction, 4),
        "other_fraction": round(max(0.0, 1.0 - sky_fraction - vegetation_fraction), 4),
    }

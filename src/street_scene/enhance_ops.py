"""Image-quality diagnostics and the enhancement operations they gate.

Every operation has a matching *test* computed from the image itself. The enhance stage
applies an operation only when its test fires, so a good photo passes through untouched.
All functions take and return BGR uint8 images.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Diagnostics:
    """Cheap no-reference quality measurements."""

    mean_luma: float  # 0..1
    spread: float  # p95 - p5 of luma, 0..1
    haze: float  # 0..1, see haze_score()
    noise_sigma: float  # estimated Gaussian sigma on the 0..255 scale
    cast: float  # grey-world deviation, 0 = neutral

    def as_dict(self) -> dict[str, float]:
        return {k: round(float(v), 4) for k, v in asdict(self).items()}


def luma(image: np.ndarray) -> np.ndarray:
    """Rec.601 luma in [0, 1]."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0


def dark_channel(image: np.ndarray, patch: int = 15) -> np.ndarray:
    """Per-pixel minimum over channels, eroded over a patch (He et al., dark channel prior)."""
    minimum = image.min(axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch))
    return cv2.erode(minimum, kernel)


def haze_score(image: np.ndarray) -> float:
    """How lifted the darkest tones are, in [0, 1].

    Haze adds airlight everywhere, so even the darkest local patches stop being dark. The
    score is the 10th percentile of the dark channel relative to the image's bright level:
    a clear photo has true blacks somewhere (score near 0); a hazy one does not.
    """
    small = _shrink(image, 480)
    dark = dark_channel(small).astype(np.float32)
    bright = float(np.percentile(small.max(axis=2), 99)) + 1e-6
    return float(np.clip(np.percentile(dark, 10) / bright, 0.0, 1.0))


def noise_sigma(image: np.ndarray) -> float:
    """Robust noise estimate (Immerkaer's Laplacian mask with a median instead of a mean)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mask = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    response = cv2.filter2D(gray, -1, mask)
    # the mask has L2 norm 6, and median(|N(0, s)|) = 0.6745 s
    return float(np.median(np.abs(response)) / (0.6745 * 6.0))


def cast_strength(image: np.ndarray) -> float:
    """Grey-world deviation: spread of the channel means relative to their average."""
    means = image.reshape(-1, 3).mean(axis=0)
    return float((means.max() - means.min()) / (means.mean() + 1e-6))


def diagnose(image: np.ndarray) -> Diagnostics:
    y = luma(_shrink(image, 640))
    p5, p95 = np.percentile(y, [5, 95])
    return Diagnostics(
        mean_luma=float(y.mean()),
        spread=float(p95 - p5),
        haze=haze_score(image),
        noise_sigma=noise_sigma(image),
        cast=cast_strength(image),
    )


def _shrink(image: np.ndarray, max_side: int) -> np.ndarray:
    h, w = image.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1.0:
        return image
    return cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


# --------------------------------------------------------------------------- operations


def denoise(image: np.ndarray, sigma: float) -> np.ndarray:
    """Non-local means with a strength tied to the estimated noise level."""
    strength = float(np.clip(0.8 * sigma, 3.0, 15.0))
    return cv2.fastNlMeansDenoisingColored(image, None, strength, strength, 5, 15)


def white_balance(image: np.ndarray) -> np.ndarray:
    """Grey-world white balance: scale each channel to the common mean."""
    data = image.astype(np.float32)
    means = data.reshape(-1, 3).mean(axis=0)
    gains = means.mean() / np.maximum(means, 1e-6)
    return np.clip(data * gains, 0, 255).astype(np.uint8)


def _guided_filter(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """Grey-guide guided filter (He et al.) built from box filters."""
    size = (2 * radius + 1, 2 * radius + 1)
    mean_g = cv2.boxFilter(guide, -1, size)
    mean_s = cv2.boxFilter(src, -1, size)
    cov = cv2.boxFilter(guide * src, -1, size) - mean_g * mean_s
    var = cv2.boxFilter(guide * guide, -1, size) - mean_g * mean_g
    a = cov / (var + eps)
    b = mean_s - a * mean_g
    return cv2.boxFilter(a, -1, size) * guide + cv2.boxFilter(b, -1, size)


def dehaze(image: np.ndarray, omega: float = 0.9, t_min: float = 0.15) -> np.ndarray:
    """Dark-channel-prior dehazing with a guided-filter-refined transmission map."""
    data = image.astype(np.float32) / 255.0
    dark = dark_channel(image).astype(np.float32) / 255.0
    # airlight: mean colour of the 0.1 % haziest pixels
    count = max(1, dark.size // 1000)
    idx = np.argpartition(dark.ravel(), -count)[-count:]
    airlight = np.maximum(data.reshape(-1, 3)[idx].mean(axis=0), 1e-3)
    normalised = (data / airlight * 255.0).clip(0, 255).astype(np.uint8)
    transmission = 1.0 - omega * dark_channel(normalised).astype(np.float32) / 255.0
    radius = max(8, min(image.shape[:2]) // 25)
    transmission = _guided_filter(luma(image), transmission, radius, 1e-3)
    transmission = np.clip(transmission, t_min, 1.0)[..., None]
    restored = (data - airlight) / transmission + airlight
    return np.clip(restored * 255.0, 0, 255).astype(np.uint8)


def gamma_to_target(image: np.ndarray, target_mean: float) -> tuple[np.ndarray, float]:
    """Brighten with the gamma that maps the current mean luma to ``target_mean``."""
    mean = float(np.clip(luma(image).mean(), 1e-3, 0.999))
    gamma = float(np.clip(np.log(target_mean) / np.log(mean), 0.3, 1.0))
    table = (np.linspace(0.0, 1.0, 256) ** gamma * 255.0).astype(np.uint8)
    return cv2.LUT(image, table), gamma


def clahe(image: np.ndarray, clip_limit: float = 2.0, grid: int = 8) -> np.ndarray:
    """Contrast-limited adaptive histogram equalisation on the L channel of LAB."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    op = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid, grid))
    lab[..., 0] = op.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

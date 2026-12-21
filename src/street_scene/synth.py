"""Synthetic imagery: rendered Turkish signs and drawn street scenes.

Used for tests (no real people or plates are needed), for the OCR evaluation with exact
ground truth, and for the composition sanity check. Everything is deterministic given a
``numpy.random.Generator``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from street_scene.types import Box

_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
)

# (background, foreground) in RGB: street-name blue, warning red, plain, motorway green, yellow
SIGN_SCHEMES = (
    ((0, 70, 160), (255, 255, 255)),
    ((190, 25, 30), (255, 255, 255)),
    ((245, 245, 240), (20, 20, 20)),
    ((0, 110, 70), (255, 255, 255)),
    ((250, 205, 20), (15, 15, 15)),
    ((40, 40, 45), (240, 240, 235)),
)

LEVELS = ("clean", "mild", "hard")


def available_fonts() -> list[str]:
    return [path for path in _FONT_CANDIDATES if Path(path).is_file()]


def load_font(size: int, index: int = 0) -> ImageFont.ImageFont:
    """A TrueType font with Turkish glyphs; falls back to Pillow's built-in face."""
    fonts = available_fonts()
    if fonts:
        return ImageFont.truetype(fonts[index % len(fonts)], size)
    return ImageFont.load_default(size)


def _wall(rng: np.random.Generator, width: int, height: int) -> np.ndarray:
    """Plain wall-like background: a base colour with smooth and fine variation."""
    base = rng.integers(90, 200, size=3).astype(np.float32)
    coarse = rng.normal(0, 10, (height // 16 + 1, width // 16 + 1, 1)).astype(np.float32)
    coarse = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC)[..., None]
    fine = rng.normal(0, 4, (height, width, 3)).astype(np.float32)
    return np.clip(base + coarse + fine, 0, 255).astype(np.uint8)


def render_sign(
    text: str,
    rng: np.random.Generator,
    level: str = "clean",
    size: tuple[int, int] = (640, 360),
) -> np.ndarray:
    """Render ``text`` (use ``\\n`` for two lines) as a sign on a wall. Returns BGR uint8."""
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}")
    width, height = size
    canvas = Image.fromarray(_wall(rng, width, height))
    draw = ImageDraw.Draw(canvas)
    background, foreground = SIGN_SCHEMES[int(rng.integers(len(SIGN_SCHEMES)))]
    font_index = int(rng.integers(max(1, len(available_fonts()))))
    lines = text.split("\n")
    font_size = int(rng.integers(34, 60)) if level != "hard" else int(rng.integers(24, 44))
    while True:
        font = load_font(font_size, font_index)
        boxes = [draw.textbbox((0, 0), line, font=font) for line in lines]
        text_w = max(b[2] - b[0] for b in boxes)
        line_h = max(b[3] - b[1] for b in boxes)
        if text_w <= width * 0.8 or font_size <= 14:
            break
        font_size -= 2
    gap = int(line_h * 0.35)
    text_h = line_h * len(lines) + gap * (len(lines) - 1)
    pad = int(line_h * 0.6)
    plate_w, plate_h = text_w + 2 * pad, text_h + 2 * pad
    x0 = int(rng.integers(8, max(9, width - plate_w - 8)))
    y0 = int(rng.integers(8, max(9, height - plate_h - 8)))
    draw.rounded_rectangle(
        (x0, y0, x0 + plate_w, y0 + plate_h), radius=8, fill=background, outline=foreground, width=3
    )
    y = y0 + pad
    for line, box in zip(lines, boxes, strict=True):
        line_w = box[2] - box[0]
        draw.text(
            (x0 + (plate_w - line_w) / 2 - box[0], y - box[1]), line, font=font, fill=foreground
        )
        y += line_h + gap
    image = cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
    return degrade_sign(image, rng, level)


def degrade_sign(image: np.ndarray, rng: np.random.Generator, level: str) -> np.ndarray:
    """Photographic degradations: perspective, blur, exposure, noise, JPEG."""
    if level == "clean":
        return image
    hard = level == "hard"
    h, w = image.shape[:2]
    jitter = (0.05 if hard else 0.02) * min(h, w)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src + rng.uniform(-jitter, jitter, (4, 2)).astype(np.float32)
    matrix = cv2.getPerspectiveTransform(src, dst)
    angle = float(rng.uniform(-6, 6) if hard else rng.uniform(-2.5, 2.5))
    rotation = np.vstack([cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0), [0, 0, 1]])
    image = cv2.warpPerspective(
        image, (rotation @ matrix).astype(np.float64), (w, h), borderMode=cv2.BORDER_REPLICATE
    )
    sigma = float(rng.uniform(1.0, 1.8) if hard else rng.uniform(0.4, 0.9))
    image = cv2.GaussianBlur(image, (0, 0), sigma)
    gain = float(rng.uniform(0.55, 1.1) if hard else rng.uniform(0.85, 1.1))
    noise = rng.normal(0, 12 if hard else 5, image.shape)
    image = np.clip(image.astype(np.float32) * gain + noise, 0, 255).astype(np.uint8)
    quality = int(rng.integers(30, 50)) if hard else int(rng.integers(65, 85))
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)


# ------------------------------------------------------------------------ street scenes


@dataclass
class SyntheticScene:
    """A drawn street scene with exact ground truth."""

    image: np.ndarray
    sky: np.ndarray  # bool mask
    vegetation: np.ndarray  # bool mask
    faces: list[Box] = field(default_factory=list)
    persons: list[Box] = field(default_factory=list)
    vehicles: list[Box] = field(default_factory=list)
    plates: list[Box] = field(default_factory=list)


def _texture(rng: np.random.Generator, height: int, width: int) -> np.ndarray:
    """High-frequency pattern standing in for identifying detail (a face, plate text)."""
    return rng.integers(0, 256, (height, width, 3), dtype=np.uint8)


def make_street_scene(
    rng: np.random.Generator,
    size: tuple[int, int] = (640, 480),
    n_people: int = 2,
    n_cars: int = 2,
) -> SyntheticScene:
    """Draw sky, buildings, trees, a road, stick people and box cars.

    "Faces" and "plates" are filled with random high-frequency texture so that tests can
    check whether that detail survives obfuscation. Nothing here depicts a real person.
    """
    width, height = size
    horizon = int(height * rng.uniform(0.40, 0.55))
    image = np.zeros((height, width, 3), np.uint8)
    sky = np.zeros((height, width), bool)
    vegetation = np.zeros((height, width), bool)

    # sky: vertical gradient, light blue
    ramp = np.linspace(0, 1, horizon)[:, None]
    image[:horizon] = (np.array([235, 170, 110]) + ramp * np.array([-15, 40, 90]))[:, None, :]
    sky[:horizon] = True

    # buildings
    x = 0
    while x < width:
        bw = int(rng.integers(60, 140))
        top = int(rng.integers(int(horizon * 0.15), int(horizon * 0.8)))
        colour = [int(v) for v in rng.integers(110, 190, 3)]
        colour[1] = min(colour[1], colour[2] + 5)  # keep walls away from green
        cv2.rectangle(image, (x, top), (min(width, x + bw), horizon), colour, -1)
        sky[top:horizon, x : x + bw] = False
        for wy in range(top + 10, horizon - 12, 24):
            for wx in range(x + 8, min(width, x + bw) - 12, 22):
                cv2.rectangle(image, (wx, wy), (wx + 10, wy + 12), (70, 60, 55), -1)
        x += bw + int(rng.integers(0, 50))

    # road and pavement
    image[horizon:] = (95, 95, 95)
    image[horizon : horizon + 8] = (150, 150, 150)
    for lx in range(0, width, 80):
        cv2.rectangle(
            image,
            (lx, (horizon + height) // 2 - 3),
            (lx + 40, (horizon + height) // 2 + 3),
            (220, 220, 220),
            -1,
        )

    # trees
    for _ in range(int(rng.integers(2, 5))):
        cx = int(rng.integers(30, width - 30))
        radius = int(rng.integers(22, 45))
        cy = horizon - radius - int(rng.integers(5, 25))
        cv2.rectangle(image, (cx - 4, cy), (cx + 4, horizon), (40, 70, 100), -1)
        mask = np.zeros((height, width), np.uint8)
        cv2.circle(mask, (cx, cy), radius, 1, -1)
        image[mask.astype(bool)] = (
            int(rng.integers(30, 60)),
            int(rng.integers(130, 175)),
            int(rng.integers(40, 70)),
        )
        vegetation |= mask.astype(bool)
        sky &= ~mask.astype(bool)
        sky[cy:horizon, cx - 4 : cx + 5] = False

    scene = SyntheticScene(image=image, sky=sky, vegetation=vegetation)

    # cars: body, cabin, wheels and a textured plate
    for _ in range(n_cars):
        cw, ch = int(rng.integers(110, 170)), int(rng.integers(55, 75))
        cx = int(rng.integers(5, width - cw - 5))
        cy = int(rng.integers(horizon + 15, height - ch - 5))
        body = [int(v) for v in rng.integers(30, 230, 3)]
        cv2.rectangle(image, (cx, cy + ch // 3), (cx + cw, cy + ch), body, -1)
        cv2.rectangle(image, (cx + cw // 5, cy), (cx + 4 * cw // 5, cy + ch // 3), body, -1)
        cv2.circle(image, (cx + cw // 5, cy + ch), ch // 6, (20, 20, 20), -1)
        cv2.circle(image, (cx + 4 * cw // 5, cy + ch), ch // 6, (20, 20, 20), -1)
        pw, ph = cw // 3, max(8, ch // 6)
        px, py = cx + (cw - pw) // 2, cy + int(ch * 0.68)
        image[py : py + ph, px : px + pw] = _texture(rng, ph, pw)
        scene.vehicles.append(Box(cx, cy, cx + cw, cy + ch + ch // 6))
        scene.plates.append(Box(px, py, px + pw, py + ph))

    # people: a body rectangle and a textured "face" disc bounding box
    for _ in range(n_people):
        ph = int(rng.integers(90, 150))
        pw = ph // 3
        px = int(rng.integers(5, width - pw - 5))
        py = int(rng.integers(max(0, horizon - ph // 2), height - ph - 2))
        head = max(12, ph // 6)
        shirt = [int(v) for v in rng.integers(30, 220, 3)]
        cv2.rectangle(image, (px, py + head), (px + pw, py + ph), shirt, -1)
        fx = px + (pw - head) // 2
        image[py : py + head, fx : fx + head] = _texture(rng, head, head)
        scene.persons.append(Box(px, py, px + pw, py + ph))
        scene.faces.append(Box(fx, py, fx + head, py + head))
        vegetation[py : py + ph, px : px + pw] = False
        sky[py : py + ph, px : px + pw] = False
    for car in scene.vehicles:
        x1, y1, x2, y2 = car.clip(width, height).to_int()
        vegetation[y1:y2, x1:x2] = False
        sky[y1:y2, x1:x2] = False

    scene.image = image
    return scene

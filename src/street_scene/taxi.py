"""Is this car a taxi? A colour rule, because the detector has no such class.

Taxis in Istanbul and most Turkish cities are painted yellow, and few private cars are. A car
is called a taxi when enough of its body is taxi yellow. The rule knows nothing else: it
misses Istanbul's turquoise and black taxis and taxis of countries that use another colour,
and it is fooled by a private yellow car.
"""

from __future__ import annotations

import cv2
import numpy as np

from street_scene.types import Box

# OpenCV HSV (hue 0-179): from warm orange-yellow to lemon, saturated, not in deep shadow
_LOW, _HIGH = (14, 120, 90), (33, 255, 255)
MIN_SHARE = 0.15  # chosen on the dev half, see reports/counting_eval.json
MIN_SIDE = 12  # below this many pixels the colour is mostly blur


def yellow_share(image: np.ndarray, box: Box) -> float:
    """Share of taxi-yellow pixels in the middle of the box, where the car body is."""
    x1, y1, x2, y2 = box.clip(image.shape[1], image.shape[0]).to_int()
    if min(x2 - x1, y2 - y1) < MIN_SIDE:
        return 0.0
    dx, dy = round((x2 - x1) * 0.12), round((y2 - y1) * 0.12)
    crop = image[y1 + dy : y2 - dy, x1 + dx : x2 - dx]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    return float(cv2.inRange(hsv, _LOW, _HIGH).mean() / 255.0)


def is_taxi(image: np.ndarray, box: Box) -> bool:
    return yellow_share(image, box) >= MIN_SHARE

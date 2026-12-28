"""Crack filter: highlights dark lines that are thinner than a chosen width."""

import cv2
import numpy as np


def crack_scores(image: np.ndarray, long_side: int, width: int) -> np.ndarray:
    """Score each pixel from 0 to 1 by how much darker it is than its close surroundings.

    The black top-hat fills in dark details narrower than `width` pixels, then subtracts the
    original. Only those details are left. The painting is shrunk to `long_side` first, never
    enlarged, so one width means roughly the same thing on every painting.
    """
    scale = min(1.0, long_side / max(image.shape[:2]))
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    lightness = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)[..., 0]
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
    return cv2.morphologyEx(lightness, cv2.MORPH_BLACKHAT, brush).astype(np.float32) / 255

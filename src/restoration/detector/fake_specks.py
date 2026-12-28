"""Draw specks onto training pictures, because almost none are labelled in the data.

Every speck is drawn by us, so we know exactly where it is.
"""

import cv2
import numpy as np

SHARPER = 4  # draw this many times larger, then shrink, so that edges look natural


def add_specks(
    image: np.ndarray, rng: np.random.Generator, chance: float = 0.5
) -> tuple[np.ndarray, np.ndarray]:
    """Return a copy of the picture (0 to 1) with specks, and a mask of where they are.

    Some pictures stay clean. In the others, most specks are light, some are dark, and a few are
    short threads.
    """
    height, width = image.shape[:2]
    marked = np.zeros((height, width), dtype=bool)
    if rng.random() > chance:
        return image, marked
    image = image.copy()
    for _ in range(int(np.exp(rng.uniform(np.log(3), np.log(80))))):
        cover, top, left = _speck(rng, height, width)
        area = np.s_[top : top + cover.shape[0], left : left + cover.shape[1]]
        around = image[area].mean(axis=(0, 1))
        if rng.random() < 0.75:
            colour = around + (rng.uniform(0.75, 1) - around) * rng.uniform(0.5, 1)
        else:
            colour = around * rng.uniform(0.1, 0.5)
        colour = np.clip(colour + rng.normal(0, 0.04, 3), 0, 1)
        solid = (cover * rng.uniform(0.6, 1))[..., None]
        image[area] = image[area] * (1 - solid) + colour * solid
        marked[area] |= cover > 0.25
    return image.astype(np.float32), marked


def _speck(rng: np.random.Generator, height: int, width: int) -> tuple[np.ndarray, int, int]:
    """How much of each pixel one speck covers, and the corner where it goes."""
    side = 20
    canvas = np.zeros((side * SHARPER, side * SHARPER), np.uint8)
    middle = side * SHARPER / 2
    if rng.random() < 0.2:
        # A thread: a short, slightly bent line.
        angle, bend = rng.uniform(0, np.pi), rng.uniform(-0.5, 0.5)
        steps = np.linspace(-1, 1, 7) * rng.uniform(2, 7) * SHARPER
        turns = angle + bend * np.linspace(-1, 1, 7)
        points = np.stack([middle + steps * np.cos(turns), middle + steps * np.sin(turns)], axis=1)
        thickness = int(rng.integers(2, 6))
        cv2.polylines(canvas, [points.round().astype(np.int32)], False, 255, thickness)
    else:
        # A dot with an uneven outline. Small ones are the most common.
        radius = np.exp(rng.uniform(np.log(0.6), np.log(3.5))) * SHARPER
        angles = np.linspace(0, 2 * np.pi, 9)[:-1]
        reach = radius * rng.uniform(0.6, 1.3, 8)
        points = np.stack([middle + reach * np.cos(angles), middle + reach * np.sin(angles)], 1)
        cv2.fillPoly(canvas, [points.round().astype(np.int32)], 255)
    cover = cv2.resize(canvas, (side, side), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    cover = cv2.GaussianBlur(cover, (0, 0), rng.uniform(0.3, 0.7))
    return cover, int(rng.integers(0, height - side)), int(rng.integers(0, width - side))

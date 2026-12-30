"""Describe every separate stroke or spot inside the suspected damage.

A crack and a painted line can look alike to the damage model. Up close they often differ: in how
long and thin they are, how sharp, what colour, and what they lie on. This module measures that.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage

SIDE = 2072  # strokes are measured with the longest side of the photo at this many pixels
AROUND = 31  # pixels: a stroke is what differs from the middle colour of a square this wide
LIGHTER, STRONGER = 5, 8  # how much it has to differ, in brightness or in colour
SMALLEST = 25  # pixels
FEATURES = 19


@dataclass(frozen=True)
class Strokes:
    features: np.ndarray  # one row for each stroke
    map: np.ndarray  # height x width: 0, or the number of a stroke, starting at 1


def at_side(image: np.ndarray, side: int = SIDE) -> np.ndarray:
    scale = side / max(image.shape[:2])
    how = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    size = tuple(max(1, round(n * scale)) for n in image.shape[1::-1])
    return image if size == image.shape[1::-1] else cv2.resize(image, size, interpolation=how)


def find_strokes(image: np.ndarray, scores: dict[str, np.ndarray], found: np.ndarray) -> Strokes:
    """`found` is True on suspected damage, and `scores` are the damage model's own scores."""
    lab8 = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    lab, base = _lab(lab8), _lab(np.dstack([cv2.medianBlur(c, AROUND) for c in cv2.split(lab8)]))
    apart = lab - base
    sharp = np.abs(cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), cv2.CV_32F))
    where, rows, total = np.zeros(found.shape, np.int32), [], 0
    for sign in (1, -1):  # lighter than the paint around it, then darker
        light = apart[..., 0] * sign
        colour = np.hypot(apart[..., 1], apart[..., 2])
        here = ((light > LIGHTER) | ((colour > STRONGER) & (light > 0))) & found
        count, names, stats, _ = cv2.connectedComponentsWithStats(here.astype(np.uint8))
        ids = np.flatnonzero(stats[:, 4] >= SMALLEST)
        ids = ids[ids > 0]
        if not len(ids):
            continue
        area, width, height = (stats[ids, n].astype(float) for n in (4, 2, 3))
        depth = cv2.distanceTransform(here.astype(np.uint8), cv2.DIST_L2, 3)
        half = np.asarray(ndimage.maximum(depth, names, ids))
        usual = np.median(np.repeat(half, np.minimum(area, 500).astype(int)))
        crowded = cv2.boxFilter(here.astype(np.float32), -1, (151, 151))

        def mean(layer, names=names, ids=ids):
            return ndimage.mean(layer, names, ids)

        rows.append(
            np.column_stack(
                [
                    np.full(len(ids), sign),
                    np.log(area),
                    np.log(half),
                    np.log(half / usual),
                    area / half**2,
                    np.log(width / height),
                    area / (width * height),
                    mean(apart[..., 0]),
                    mean(np.abs(apart[..., 1])),
                    mean(np.abs(apart[..., 2])),
                    mean(lab[..., 0]),
                    mean(np.hypot(lab[..., 1], lab[..., 2])),
                    mean(base[..., 0]),
                    mean(np.hypot(base[..., 1], base[..., 2])),
                    ndimage.standard_deviation(lab[..., 0], names, ids),
                    mean(sharp),
                    mean(scores["missing_paint"]),
                    mean(scores["thin_lines"]),
                    mean(crowded),
                ]
            )
        )
        new = np.zeros(count, np.int32)
        new[ids] = np.arange(len(ids)) + total + 1
        where = np.where(new[names] > 0, new[names], where)
        total += len(ids)
    return Strokes(np.vstack(rows) if rows else np.zeros((0, FEATURES)), where)


def _lab(lab8: np.ndarray) -> np.ndarray:
    lab = lab8.astype(np.float32)
    lab[..., 0] *= 100 / 255
    lab[..., 1:] -= 128
    return lab

"""Decide which suspected damage might be painted on purpose, so that the app can ask about it.

The model is a small set of decision trees, trained by `train.py` with scikit-learn and saved as
plain numbers, so that the app doesn't need scikit-learn.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

from restoration.second_look.strokes import at_side, find_strokes

PAINTED = 0.1  # a stroke less likely than this to be damage is almost surely brushwork
UNSURE = 0.4  # not enough by itself to leave a stroke alone, only if it is slanted too
REACH = 8  # pixels: a doubt covers the marked paint this close to the stroke
KINDS = ("missing_paint", "thin_lines")


@dataclass(frozen=True)
class Trees:
    start: float
    feature: np.ndarray  # trees x nodes. The first node of a tree is at 0
    cut: np.ndarray
    left: np.ndarray
    right: np.ndarray  # a leaf points to itself on both sides
    value: np.ndarray

    def damage(self, features: np.ndarray) -> np.ndarray:
        """How likely each stroke is to be damage, from 0 to 1."""
        total = np.full(len(features), self.start)
        rows = np.arange(len(features))
        for feature, cut, left, right, value in zip(
            self.feature, self.cut, self.left, self.right, self.value, strict=True
        ):
            at = np.zeros(len(features), int)
            while True:
                below = features[rows, feature[at]] <= cut[at]
                step = np.where(below, left[at], right[at])
                if (step == at).all():
                    break
                at = step
            total += value[at]
        return 1 / (1 + np.exp(-total))


def load_trees(path: Path, level: str) -> Trees:
    with np.load(path) as saved:
        names = Trees.__dataclass_fields__
        return Trees(**{n: saved[f"{level}_{n}"] for n in names})


def might_be_painted(
    trees: Trees,
    image: np.ndarray,
    scores: dict[str, np.ndarray],
    found: np.ndarray,
    below: float = PAINTED,
) -> np.ndarray:
    """True on the part of `found` that is less likely than `below` to be damage."""
    small = at_side(image)
    size = small.shape[1::-1]
    low = {k: cv2.resize(scores[k], size, interpolation=cv2.INTER_AREA) for k in KINDS}
    here = cv2.resize(found.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    strokes = find_strokes(small, low, here)
    if not len(strokes.features):
        return np.zeros(found.shape, bool)
    doubtful = near(strokes.map, trees.damage(strokes.features) < below)
    back = cv2.resize(doubtful.astype(np.uint8), found.shape[::-1], interpolation=cv2.INTER_NEAREST)
    return (back > 0) & found


def near(strokes: np.ndarray, painted: np.ndarray) -> np.ndarray:
    """True where the closest stroke is one of the `painted` ones, and is within reach."""
    far, (rows, cols) = ndimage.distance_transform_edt(strokes == 0, return_indices=True)
    return np.r_[False, painted][strokes[rows, cols]] & (far < REACH)

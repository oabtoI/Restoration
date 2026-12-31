"""Describe each suspected mark in numbers, so that a model can learn which a person approves."""

import cv2
import numpy as np
from scipy import ndimage

from restoration.second_look.strokes import at_side

AROUND = 31  # pixels: a mark is compared with the middle colour of a square this wide
CROWD = 151  # pixels: how much suspected damage there is nearby
KINDS = ("missing_paint", "thin_lines", "specks", "might_be_painted")
NAMES = (
    *(f"is {kind}" for kind in KINDS),
    "best score",  # the damage model's own score, as log odds
    "missing paint score",
    "thin line score",
    "rank in this painting",  # of the best score, among marks of the same kind
    "size",
    "thickness",
    "length for its thickness",
    "wide or tall",
    "how full its box is",
    "lighter or darker",
    "difference in brightness",
    "difference in colour",
    "brightness",
    "colourfulness",
    "redness",
    "yellowness",
    "brightness around it",
    "colourfulness around it",
    "unevenness",
    "sharpness",
    "damage nearby",
    "distance from the edge",
)


def describe(image: np.ndarray, where: np.ndarray, marks: list, scores: dict) -> np.ndarray:
    """One row for each of `marks`, in order. `where` has the number of a mark at each pixel.

    `marks` need an `id`, a `kind` and a `confidence`. Faded and worn areas can't be described.
    """
    if not marks:
        return np.zeros((0, len(NAMES)))
    small = at_side(image)
    size = small.shape[1::-1]
    ids = np.array([m.id for m in marks])
    names = _shrink(where, size, ids)
    scores = {
        k: cv2.resize(scores[k].astype(np.float32), size, interpolation=cv2.INTER_AREA)
        for k in ("missing_paint", "thin_lines")
    }
    lab8 = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
    lab, base = (
        _lab(x) for x in (lab8, np.dstack([cv2.medianBlur(c, AROUND) for c in cv2.split(lab8)]))
    )
    apart = lab - base
    sharp = np.abs(cv2.Laplacian(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), cv2.CV_32F))
    crowd = cv2.boxFilter((names > 0).astype(np.float32), -1, (CROWD, CROWD))
    depth = cv2.distanceTransform((names > 0).astype(np.uint8), cv2.DIST_L2, 3)

    flat = names.ravel()
    on = np.flatnonzero(flat)
    label, most = flat[on], int(ids.max()) + 1
    area = np.maximum(np.bincount(label, minlength=most)[ids], 1).astype(float)

    def mean(layer: np.ndarray) -> np.ndarray:
        return np.bincount(label, layer.ravel()[on].astype(float), minlength=most)[ids] / area

    half = np.maximum(ndimage.maximum(depth, names, ids), 1)
    boxes = ndimage.find_objects(names, max_label=most - 1)
    box = np.array([_box(boxes[i - 1]) for i in ids], float)  # top, left, height, width
    centre = (box[:, :2] + box[:, 2:] / 2) / names.shape
    light = lab[..., 0]
    brightness = mean(light)
    kind = np.array([m.kind for m in marks])
    best = np.clip([m.confidence for m in marks], 0.01, 0.99)
    rank = np.zeros(len(marks))
    for k in np.unique(kind):
        here = kind == k
        rank[here] = (best[here].argsort().argsort() + 0.5) / here.sum()
    columns = [
        *((kind == k).astype(float) for k in KINDS),
        np.log(best / (1 - best)),
        mean(scores["missing_paint"]),
        mean(scores["thin_lines"]),
        rank,
        np.log(area),
        np.log(half),
        np.log(area / half**2),
        np.log(box[:, 3] / box[:, 2]),
        area / (box[:, 2] * box[:, 3]),
        mean(apart[..., 0]),
        mean(np.abs(apart[..., 0])),
        mean(np.hypot(apart[..., 1], apart[..., 2])),
        brightness,
        mean(np.hypot(lab[..., 1], lab[..., 2])),
        mean(lab[..., 1]),
        mean(lab[..., 2]),
        mean(base[..., 0]),
        mean(np.hypot(base[..., 1], base[..., 2])),
        np.sqrt(np.maximum(mean(light**2) - brightness**2, 0)),
        mean(sharp),
        mean(crowd),
        np.minimum(centre, 1 - centre).min(axis=1),
    ]
    return np.column_stack(columns)


def _shrink(where: np.ndarray, size: tuple[int, int], ids: np.ndarray) -> np.ndarray:
    """The map at the size used here. Marks too small to survive keep one pixel."""
    small = cv2.resize(where.astype(np.int32), size, interpolation=cv2.INTER_NEAREST)
    lost = np.setdiff1d(ids, small)
    if len(lost):
        rows, cols = np.nonzero(np.isin(where, lost))
        height, width = where.shape
        at = rows * size[1] // height, cols * size[0] // width
        small[at] = where[rows, cols]
    return small


def _box(slices: tuple | None) -> tuple[int, int, int, int]:
    if slices is None:  # hidden by another lost mark on the same pixel
        return 0, 0, 1, 1
    rows, cols = slices
    return rows.start, cols.start, rows.stop - rows.start, cols.stop - cols.start


def _lab(lab8: np.ndarray) -> np.ndarray:
    lab = lab8.astype(np.float32)
    lab[..., 0] *= 100 / 255
    lab[..., 1:] -= 128
    return lab

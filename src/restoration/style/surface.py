"""Give repainted parts the painting's own surface: its cracks, canvas weave and fine brushwork.

The painting model leaves its paint smoother than the painting. Made-up grain doesn't look like
cracks, so the surface is copied from surviving paint nearby, one square at a time. Each square
comes from paint of a similar colour without painted edges, and is chosen to carry on the lines
that already lead into it. Neighbours are cut along the line where they agree best, so that no
seam shows (image quilting, Efros and Freeman, 2001).

Copied cracks are as much a guess as the paint under them.
"""

import cv2
import numpy as np

SQUARE = 48  # side of a copied square, for a loss about 250 pixels wide. Wider ones scale it up
OVERLAP = 0.25  # of the square's side
FINE = 1 / 16  # detail smaller than this, as a share of the square, belongs to the surface
REACH = 0.8  # how far from the loss to look, as a share of its width
CALM = 0.35  # the share of nearby squares that count as free of painted edges
BUSY = 0.6  # how strongly to avoid paint with small shapes in it
ROUGH = 6.0  # how strongly to avoid paint that is rougher than usual
SOFTEN = 0.3  # how much of the new paint's own fine detail makes way. More would blur the eyes
TINT = 0.5  # how much of the surface's colour is copied, beside its light and dark
CHOICES = 6  # pick among this many good squares, so that one isn't repeated


def add_surface(
    painted: np.ndarray, holes: np.ndarray, own: np.ndarray | None = None, seed: int = 0
) -> np.ndarray:
    """Copy the surface of the paint around `holes` onto what was painted inside them.

    With `own`, it only comes from the paint that `own` marks. Where too little paint survives to
    copy from, the picture comes back unchanged.
    """
    if not holes.any():
        return painted.copy()
    width = float(np.sqrt(holes.sum()))
    side = int(round(SQUARE * np.clip(width / 250, 0.5, 3)))
    lap, fine = max(4, round(OVERLAP * side)), FINE * side
    rows, columns = np.nonzero(holes)
    reach = int(max(REACH * width, 2 * side))
    view = tuple(slice(max(0, at.min() - reach), at.max() + reach + 1) for at in (rows, columns))
    lost = holes[view]
    if min(lost.shape) <= side:
        return painted.copy()
    paint = ~lost if own is None else ~lost & own[view]
    lab = cv2.cvtColor(painted[view].astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    whole = cv2.erode(paint.astype(np.uint8), np.ones((side, side)), anchor=(0, 0), borderValue=0)
    whole = _corners(whole, side) > 0
    if whole.sum() < 50:
        return painted.copy()

    relief = (lab - _smooth(lab, paint, fine)) * paint[..., None]
    usual = np.median(np.abs(relief[paint]), axis=0) / 0.6745
    relief = relief.clip(-4 * usual - 1, 4 * usual + 1).astype(np.float32)
    copied = _quilt(relief, lab, lost, paint, whole, side, lap, np.random.default_rng(seed))

    light = lab[..., 0]
    detail = light - cv2.GaussianBlur(light, (0, 0), fine)
    strong = np.abs(detail) / (3 * np.abs(relief[paint][:, 0]).mean() + 1e-3) - 1
    kept = cv2.GaussianBlur(strong.clip(0, 1), (0, 0), 1.0)  # eyes, lips and other sharp lines
    lab[..., 0] += copied[..., 0] - SOFTEN * detail * (1 - kept)
    lab[..., 1:] += TINT * copied[..., 1:]
    new = (cv2.cvtColor(lab, cv2.COLOR_LAB2RGB) * 255).clip(0, 255).round().astype(np.uint8)
    result = painted.copy()
    result[view][lost] = new[lost]
    return result


def _quilt(relief, lab, lost, paint, whole, side, lap, rng) -> np.ndarray:
    """Cover the loss with squares of `relief`, each starting where `whole` allows one."""
    height, width = lost.shape
    broad = cv2.GaussianBlur(lab, (0, 0), side / 12)
    tones = _corners(cv2.boxFilter(broad, -1, (side, side), anchor=(0, 0)), side)
    base = _smooth(lab[..., :1], paint, side / 19)[..., 0]
    slope = np.hypot(cv2.Sobel(base, -1, 1, 0), cv2.Sobel(base, -1, 0, 1))
    edge = _corners(cv2.dilate(slope, np.ones((side, side)), anchor=(side - 1, side - 1)), side)
    edges = 3 * np.maximum(edge / max(np.quantile(edge[whole], CALM), 1e-3) - 1, 0)
    # Hair, lace and other small shapes aren't surface either.
    shapes = _smooth(lab[..., :1], paint, FINE * side) - _smooth(lab[..., :1], paint, side / 4)
    busy = cv2.GaussianBlur(np.abs(shapes[..., 0]), (0, 0), side / 4)
    edges += BUSY * _corners(cv2.boxFilter(busy, -1, (side, side), anchor=(0, 0)), side)
    light = relief[..., 0].copy()
    usual = max(float((light[paint] ** 2).mean()), 1e-3)
    # Nor is anything much rougher than most paint nearby, such as a ribbon beside a smooth face.
    power = cv2.boxFilter(light**2, -1, (side, side), anchor=(0, 0))
    rough = np.sqrt(_corners(power, side).clip(0))
    edges += ROUGH * np.maximum(rough / max(float(np.median(rough[whole])), 1e-3) - 1, 0)
    result, done = relief.copy(), paint.copy()
    covered = ~lost
    rows, columns = np.nonzero(lost)
    for top in range(rows.min() - lap, rows.max() + 1, side - lap):
        for left in range(columns.min() - lap, columns.max() + 1, side - lap):
            top_, left_ = np.clip(top, 0, height - side), np.clip(left, 0, width - side)
            here = slice(top_, top_ + side), slice(left_, left_ + side)
            if covered[here].all():
                continue
            known = done[here]
            tone = broad[here][lost[here]].mean(axis=0)
            cost = 0.02 * ((tones - tone) ** 2 * np.float32([0.25, 1, 1])).sum(axis=2) + edges
            if known.sum() > 20:
                mask = known.astype(np.float32)
                apart = cv2.matchTemplate(
                    light, result[here][..., 0] * mask, cv2.TM_SQDIFF, mask=mask
                )
                cost += apart / mask.sum() / usual
            cost[~whole] = np.inf
            best = np.argpartition(cost.ravel(), CHOICES)[:CHOICES]
            y, x = np.unravel_index(best[rng.integers(CHOICES)], whole.shape)
            square = relief[y : y + side, x : x + side]
            use = _cut((result[here][..., 0] - square[..., 0]) ** 2, known, lap) & lost[here]
            result[here][use] = square[use]
            done[here] |= lost[here]
            covered[here] = True
    return result


def _cut(apart: np.ndarray, known: np.ndarray, lap: int) -> np.ndarray:
    """Where to use the new square: up to the best seam on every side that has a neighbour."""
    use = np.ones(known.shape, bool)
    for turns in range(4):  # rot90 gives views, so this changes `use` itself
        if np.rot90(known, turns)[:, :lap].mean() > 0.5:
            np.rot90(use, turns)[:, :lap] &= _seam(np.rot90(apart, turns)[:, :lap])
    return use | ~known


def _seam(apart: np.ndarray) -> np.ndarray:
    """True to the right of the path from top to bottom along which two squares differ least."""
    total = apart.astype(np.float64)
    for row in range(1, len(total)):
        above = np.pad(total[row - 1], 1, constant_values=np.inf)
        total[row] += np.minimum(np.minimum(above[:-2], above[1:-1]), above[2:])
    right = np.zeros(apart.shape, bool)
    at = int(total[-1].argmin())
    for row in range(len(total) - 1, -1, -1):
        right[row, at:] = True
        if row:
            start = max(0, at - 1)
            at = start + int(total[row - 1, start : at + 2].argmin())
    return right


def _corners(values: np.ndarray, side: int) -> np.ndarray:
    """Only the places where a whole square to the right and below still fits."""
    return values[: len(values) - side + 1, : values.shape[1] - side + 1]


def _smooth(values: np.ndarray, known: np.ndarray, size: float) -> np.ndarray:
    """Blur without mixing in anything that isn't `known`."""
    share = known.astype(np.float32)
    total = cv2.GaussianBlur(values * share[..., None], (0, 0), size).reshape(values.shape)
    return total / np.maximum(cv2.GaussianBlur(share, (0, 0), size), 1e-3)[..., None]

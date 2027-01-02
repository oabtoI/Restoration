"""Scores for damage detection.

Every function takes boolean masks of the same shape. `scored` marks the pixels that count; pass
`labels.scored_mask(...)` so the area around the artwork is ignored.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt


@dataclass(frozen=True)
class Counts:
    """Correctly found, falsely flagged and missed damage pixels."""

    tp: int
    fp: int
    fn: int

    def __add__(self, other: "Counts") -> "Counts":
        return Counts(self.tp + other.tp, self.fp + other.fp, self.fn + other.fn)

    @property
    def precision(self) -> float:
        return _ratio(self.tp, self.tp + self.fp)

    @property
    def recall(self) -> float:
        return _ratio(self.tp, self.tp + self.fn)

    @property
    def f1(self) -> float:
        """NaN when there is no damage and none was predicted, because F1 is undefined there."""
        return _ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn)

    @property
    def iou(self) -> float:
        return _ratio(self.tp, self.tp + self.fp + self.fn)


def count(pred: np.ndarray, truth: np.ndarray, scored: np.ndarray | None = None) -> Counts:
    """Compare a predicted mask with the true one."""
    pred, truth, scored = _check(pred, truth, scored)
    return Counts(
        tp=int(np.count_nonzero(pred & truth & scored)),
        fp=int(np.count_nonzero(pred & ~truth & scored)),
        fn=int(np.count_nonzero(~pred & truth & scored)),
    )


def tolerant_f1(
    pred: np.ndarray, truth: np.ndarray, tolerance: float, scored: np.ndarray | None = None
) -> float:
    """F1 that accepts a pixel within `tolerance` pixels of the right place.

    Cracks can be 1 or 2 pixels wide, so a tiny shift ruins ordinary F1 even when a person would
    call the prediction correct.
    """
    pred, truth, scored = _check(pred, truth, scored)
    pred, truth = pred & scored, truth & scored
    if not pred.any() and not truth.any():
        return float("nan")
    if not pred.any() or not truth.any():
        return 0.0
    precision = float(np.mean(distance_transform_edt(~truth)[pred] <= tolerance))
    recall = float(np.mean(distance_transform_edt(~pred)[truth] <= tolerance))
    return _ratio(2 * precision * recall, precision + recall, empty=0.0)


def paired_bootstrap(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    *,
    series: Sequence | None = None,
    samples: int = 10_000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Average gain of model B over model A, with a 95% range.

    Each position must be the same painting in both lists. If the range includes 0, the test set
    is too small to say that B is better. Paintings where either score is NaN are skipped.

    `series` names the series each painting belongs to. Panels of one series look alike, so they
    are drawn together. Counting them apart would make the range too narrow.
    """
    a, b = np.asarray(scores_a, dtype=float), np.asarray(scores_b, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("scores must be two lists of the same length")
    both = ~np.isnan(a) & ~np.isnan(b)
    gain = (b - a)[both]
    if gain.size == 0:
        raise ValueError("no painting has a score from both models")
    names = np.arange(a.size) if series is None else np.asarray(series)
    member = np.unique(names[both], return_inverse=True)[1]
    total, size = np.bincount(member, gain), np.bincount(member)
    picks = np.random.default_rng(seed).integers(0, size.size, size=(samples, size.size))
    low, high = np.percentile(total[picks].sum(axis=1) / size[picks].sum(axis=1), [2.5, 97.5])
    return float(gain.mean()), float(low), float(high)


def _check(pred, truth, scored):
    if scored is None:
        scored = np.ones(truth.shape, dtype=bool)
    for name, mask in (("pred", pred), ("truth", truth), ("scored", scored)):
        if mask.dtype != bool:
            raise TypeError(f"{name} must be a boolean mask, got {mask.dtype}")
        if mask.shape != truth.shape:
            raise ValueError(f"{name} has shape {mask.shape}, expected {truth.shape}")
    return pred, truth, scored


def _ratio(top: float, bottom: float, empty: float = float("nan")) -> float:
    return top / bottom if bottom else empty

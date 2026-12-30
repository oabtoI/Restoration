"""Learn which suspected marks a person approves.

The model is one weight for each measurement from `describe.py`, so it is quick enough to learn
again after every click, and it starts out useful. It learns in three steps, each starting from the
one before and moving away only as far as the answers support:

1. The app ships with weights learned from paintings with hand-drawn damage labels.
2. The reviews saved on this computer turn those into this person's weights.
3. The answers given so far on the open painting adjust them to that painting.
"""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HOLD = 3.0  # how firmly the weights stay where they were. One answer pulls with a strength of 1
HOLD_LEVEL = 0.3  # the same for the overall share of marks that is approved, which varies more
FURTHEST = 5.0  # no measurement counts as more unusual than this many standard deviations


@dataclass(frozen=True)
class Taste:
    middle: np.ndarray  # of each measurement, and how much it varies
    scale: np.ndarray
    weights: np.ndarray  # one for each measurement, and the overall level at the end

    def chance(self, features: np.ndarray) -> np.ndarray:
        """How likely each mark is to be approved, from 0 to 1."""
        return _squash(self._ready(features) @ self.weights)

    def after(
        self,
        features: np.ndarray,
        approved: np.ndarray,
        strength: np.ndarray | None = None,
        hold: float = HOLD,
        hold_level: float = HOLD_LEVEL,
    ) -> "Taste":
        """The taste once these answers are taken into account. With no answers, it is the same."""
        if not len(features):
            return self
        strength = np.ones(len(features)) if strength is None else strength
        ready, approved = self._ready(features), np.asarray(approved, float)
        holds = np.full(len(self.weights), hold)
        holds[-1] = hold_level

        def error(weights: np.ndarray) -> tuple[float, np.ndarray]:
            total, moved = ready @ weights, weights - self.weights
            wrong = strength * (_squash(total) - approved)
            size = (strength * (np.logaddexp(0, total) - approved * total)).sum()
            return size + (holds * moved**2).sum() / 2, ready.T @ wrong + holds * moved

        found = minimize(error, self.weights, jac=True, method="L-BFGS-B")
        return replace(self, weights=found.x)

    def _ready(self, features: np.ndarray) -> np.ndarray:
        steps = ((features - self.middle) / self.scale).clip(-FURTHEST, FURTHEST)
        return np.column_stack([steps, np.ones(len(features))])


def first_taste(features: np.ndarray, approved: np.ndarray, strength: np.ndarray) -> Taste:
    """Learn from nothing. `strength` should add up to 1 for each painting."""
    scale = features.std(axis=0)
    # Kinds of mark that the practice paintings don't have still need a sensible size.
    blank = Taste(
        features.mean(axis=0), np.where(scale > 1e-6, scale, 0.5), np.zeros(features.shape[1] + 1)
    )
    return blank.after(features, approved, strength, hold=0.1, hold_level=1e-6)


def save_taste(path: Path, taste: Taste) -> None:
    np.savez(path, **vars(taste))


def load_taste(path: Path) -> Taste:
    with np.load(path) as saved:
        return Taste(**saved)


def _squash(total: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-total))

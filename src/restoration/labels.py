"""Damage classes used by ARTeFACT and the three groups this project scores."""

import numpy as np

CLEAN = 0
BACKGROUND = 255  # the area around the artwork, never scored

CLASSES = {
    1: "Material loss",
    2: "Peel",
    3: "Dust",
    4: "Scratch",
    5: "Hair",
    6: "Dirt",
    7: "Fold",
    8: "Writing",
    9: "Cracks",
    10: "Staining",
    11: "Stamp",
    12: "Sticker",
    13: "Puncture",
    14: "Burn marks",
    15: "Lightleak",
}

GROUPS = {
    "missing_paint": (1, 2, 13),
    "thin_lines": (4, 7, 9),
    "surface_marks": (3, 5, 6, 10, 14),
}

# Writing, stamps, stickers and light leaks count as damage in ARTeFACT, so they count in the
# damaged-vs-undamaged score. They fit none of our groups, so group scores skip those pixels.
UNGROUPED = (8, 11, 12, 15)


def damage_mask(labels: np.ndarray) -> np.ndarray:
    """True where a pixel has any kind of damage."""
    return (labels != CLEAN) & (labels != BACKGROUND)


def scored_mask(labels: np.ndarray) -> np.ndarray:
    """True where a pixel belongs to the artwork and should be scored."""
    return labels != BACKGROUND


def group_mask(labels: np.ndarray, group: str) -> np.ndarray:
    """True where a pixel has damage from one group."""
    return np.isin(labels, GROUPS[group])


def group_scored_mask(labels: np.ndarray) -> np.ndarray:
    """Like scored_mask, but also skips damage that belongs to no group."""
    return scored_mask(labels) & ~np.isin(labels, UNGROUPED)

"""Sort many marks into a few groups, so that a person can review them together.

Marks share a group when they are the same kind, lie on the same part of the painting (such as the
background or the clothes) and are close to each other. A mark with a question of its own stays
alone. Grouping never changes a mark.
"""

from dataclasses import dataclass

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

from restoration.app.analyse import FADED, WORN, Marks

# How far apart two marks in a group may be, as a share of the longest side. Specks are tiny and lie
# all over a painting, so their groups can be wider.
SPREAD = {"missing_paint": 0.28, "thin_lines": 0.28, "specks": 0.6}
GRID = 40  # marks are sorted by which square of this grid they are in, to stay quick
ALONE = (FADED, WORN)  # each of these already covers a whole area
ROWS, COLS = ("top", "middle", "bottom"), ("left", "centre", "right")


@dataclass(frozen=True)
class Group:
    kind: str
    place: str  # where on the painting, such as "top left"
    marks: list[int]
    area: int  # pixels


def group_marks(found: Marks, areas: np.ndarray | None = None) -> list[Group]:
    """Put every mark in exactly one group. The largest groups of each kind come first.

    `areas` has a number for every pixel, from `find_areas`. Marks on different areas stay apart.
    """
    if not found.marks:
        return []
    height, width = found.map.shape
    longest = max(height, width)
    centres = np.array([(m.box[0] + m.box[2] / 2, m.box[1] + m.box[3] / 2) for m in found.marks])
    parts = _areas_of(found, areas)
    together: dict[tuple, list[int]] = {}
    for n, mark in enumerate(found.marks):
        key = (mark.kind, n) if mark.kind in ALONE or mark.ask else (mark.kind, "part", parts[n])
        together.setdefault(key, []).append(n)
    groups = []
    for (kind, *_), members in together.items():
        members = np.array(members)
        for near in _split(centres[members], longest, SPREAD.get(kind, 0.28)):
            chosen = [found.marks[n] for n in members[near]]
            weights = np.array([m.area for m in chosen], float)
            middle = np.average(centres[members[near]], axis=0, weights=weights)
            place = _place(middle / (width, height))
            groups.append(Group(kind, place, [m.id for m in chosen], int(weights.sum())))
    kinds = list(dict.fromkeys(m.kind for m in found.marks))
    return sorted(groups, key=lambda g: (kinds.index(g.kind), -g.area))


def _areas_of(found: Marks, areas: np.ndarray | None) -> list[int]:
    """The area that holds most of each mark."""
    if areas is None:
        return [0] * len(found.marks)
    wanted = np.zeros((max(m.id for m in found.marks) + 1, int(areas.max()) + 1), np.int64)
    rows, cols = np.nonzero(found.map)
    np.add.at(wanted, (found.map[rows, cols], areas[rows, cols]), 1)
    return [int(wanted[m.id].argmax()) for m in found.marks]


def _split(centres: np.ndarray, longest: int, spread: float) -> list[np.ndarray]:
    """Split marks so that no two in a group are much further apart than `spread`."""
    squares, square = np.unique((centres / longest * GRID).astype(int), axis=0, return_inverse=True)
    square = square.ravel()
    if len(squares) == 1:
        return [np.arange(len(centres))]
    names = fcluster(linkage(squares, "complete"), spread * GRID, "distance")[square]
    return [np.flatnonzero(names == n) for n in np.unique(names)]


def _place(middle: np.ndarray) -> str:
    col, row = (int(min(2, max(0, m * 3))) for m in middle)
    if (row, col) == (1, 1):
        return "centre"
    return f"{ROWS[row]} {COLS[col]}"

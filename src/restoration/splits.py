"""Divide the ARTeFACT paintings into five test groups ("folds").

    python -m restoration.splits

Each fold is the test set once, while the model trains on the other four. Photos of the same
artwork, and panels from one series, always share a fold. Folds are balanced by material and
damage type.
"""

import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from restoration.data.artefact import REVISION, Record, read_index
from restoration.data.duplicates import read_duplicates
from restoration.labels import GROUPS

SPLIT_PATH = Path("splits/paintings_5fold.json")
SERIES_PATH = Path("splits/same_series.json")


def read_series(path: Path = SERIES_PATH) -> list[tuple[str, str]]:
    """Pairs of paintings that belong to one series, checked by eye."""
    series = json.loads(path.read_text())["series"]
    return [(s["ids"][0], other) for s in series for other in s["ids"][1:]]


def group_linked(ids: Iterable[str], pairs: Iterable[tuple[str, str]]) -> list[list[str]]:
    """Merge linked images, so if A matches B and B matches C, all three stay together."""
    parent = {i: i for i in ids}

    def root(i: str) -> str:
        while parent[i] != i:
            i = parent[i]
        return i

    for a, b in pairs:
        if a in parent and b in parent:
            parent[root(a)] = root(b)
    groups: dict[str, list[str]] = {}
    for i in sorted(parent):
        groups.setdefault(root(i), []).append(i)
    return sorted(groups.values())


def series_of(ids: Iterable[str]) -> list[int]:
    """A number for each painting, the same for photos of one artwork and panels of one series."""
    ids = list(ids)
    groups = group_linked(ids, read_duplicates() + read_series())
    number = {i: n for n, group in enumerate(groups) for i in group}
    return [number[i] for i in ids]


def traits(record: Record) -> list[str]:
    """What the folds should share out evenly."""
    damage = [name for name, classes in GROUPS.items() if set(classes) & set(record.classes)]
    return ["painting", record.material, *damage]


def make_folds(groups: list[list[str]], records: dict[str, Record], folds: int = 5) -> list[list]:
    """Place each group where it unbalances the folds least, starting with the rarest traits."""
    totals = Counter(t for group in groups for i in group for t in traits(records[i]))
    needs = {
        tuple(group): Counter(t for i in group for t in traits(records[i])) for group in groups
    }
    order = sorted(needs, key=lambda g: (-len(g), min(totals[t] for t in needs[g]), g))
    held = [Counter() for _ in range(folds)]
    result: list[list[str]] = [[] for _ in range(folds)]
    for group in order:

        def crowding(fold: int, need: Counter = needs[group]) -> float:
            return sum(held[fold][t] * n / totals[t] for t, n in need.items())

        best = min(range(folds), key=lambda f: (crowding(f), len(result[f]), f))
        held[best] += needs[group]
        result[best] += group
    return [sorted(fold) for fold in result]


def build_split() -> dict:
    records = {r.id: r for r in read_index()}
    paintings = [i for i, r in records.items() if r.is_painting]
    pairs = read_duplicates()
    # A non-painting that shows a test painting would leak the answer, so it is never trained on.
    excluded = sorted({other for _, other in pairs if not records[other].is_painting})
    return {
        "dataset_revision": REVISION,
        "folds": make_folds(group_linked(paintings, pairs + read_series()), records),
        "extra_training": sorted(
            i for i, r in records.items() if not r.is_painting and i not in excluded
        ),
        "excluded": excluded,
    }


def read_split(fold: int, path: Path = SPLIT_PATH) -> tuple[list[str], list[str], list[str]]:
    """Return training paintings, extra training images and test paintings for one fold."""
    split = json.loads(path.read_text())
    test = split["folds"][fold]
    train = [i for n, ids in enumerate(split["folds"]) if n != fold for i in ids]
    return train, split["extra_training"], test


if __name__ == "__main__":
    new_split = build_split()
    SPLIT_PATH.parent.mkdir(exist_ok=True)
    SPLIT_PATH.write_text(json.dumps(new_split, indent=2) + "\n")
    by_id = {r.id: r for r in read_index()}
    for number, ids in enumerate(new_split["folds"]):
        print(f"Fold {number}:", dict(Counter(t for i in ids for t in traits(by_id[i]))))
    print(f"Extra training: {len(new_split['extra_training'])}")
    print(f"Excluded: {len(new_split['excluded'])}")

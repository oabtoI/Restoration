"""Practise on paintings with known answers, and test how much learning from approvals helps.

    python -m restoration.approvals.practise

A made-up person stands in for the real one. They approve a mark when at least half of it lies on
damage in ARTeFACT's hand-drawn labels, and reject it otherwise. This saves the weights the app
starts with, and `results/approvals.json`. The 20 real damaged paintings are not used.

Needs the search maps from `python -m restoration.second_look.train`.
"""

import argparse
import json
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from restoration.app import analyse
from restoration.app.analyse import LEVELS, WEIGHTS_DIR, separate_marks
from restoration.approvals import describe as describing
from restoration.approvals.describe import describe
from restoration.approvals.learn import Taste, first_taste, save_taste
from restoration.labels import BACKGROUND, group_mask
from restoration.saved import check_made_from, whole_file
from restoration.second_look import lines
from restoration.second_look.lines import narrow
from restoration.second_look.train import MAPS, grown
from restoration.splits import SPLIT_PATH

LESSONS = Path("outputs/approvals")
RESULTS = Path("results/approvals.json")
MOST = 2000  # pixels: a mark bigger than this doesn't count for more
REPEATS = 5
SUGGEST = 0.3  # the same as in the app
REVIEWED = (0, 3, 5, 10, 20, 35)  # whole paintings
ANSWERED = (0, 5, 10, 20, 40)  # marks on the painting itself
ENOUGH = 60  # a painting needs this many marks for the second test
PICKY = 10.0  # how much one reviewed painting counts, when learning one person's taste


def lessons(path: Path) -> dict[str, np.ndarray]:
    """Every suspected mark on one painting, and what the labels say about it."""
    cv2.setNumThreads(1)
    kept = LESSONS / path.name
    if not kept.exists():
        cutoffs = json.loads((WEIGHTS_DIR / "cutoffs.json").read_text())
        with np.load(path) as saved:
            image, labels = saved["image"], saved["labels"]
            scores = {k: saved[k].astype(np.float32) for k in ("missing_paint", "thin_lines")}
        scores["specks"] = np.zeros_like(scores["thin_lines"])  # the labels have too few to learn
        answers = {"real": grown((labels != 0) & (labels != BACKGROUND), 3)}
        answers |= {group: grown(group_mask(labels, group), 3) for group in ("missing_paint",)}
        answers["outside"] = labels == BACKGROUND
        result = {}
        for level in LEVELS:
            found = separate_marks(scores, {k: cutoffs[level][k] for k in scores})
            where = np.where(narrow(image, found.map > 0), found.map, 0)
            area = np.bincount(where.ravel(), minlength=len(found.marks) + 1)
            marks = [m for m in found.marks if area[m.id]]
            ids = np.array([m.id for m in marks], int)
            result[f"{level}_features"] = describe(image, where, marks, scores)
            result[f"{level}_area"] = area[ids]
            for name, mask in answers.items():
                on = np.bincount(where[mask], minlength=len(area))
                result[f"{level}_{name}"] = on[ids] / area[ids]
        with whole_file(kept) as file:
            np.savez(file, **result)
    with np.load(kept) as saved:
        return dict(saved)


def answers(lesson: dict, level: str, person: str = "real") -> tuple[np.ndarray, ...]:
    """The measurements, the answers and the strength of each, leaving out the picture's border."""
    use = lesson[f"{level}_outside"] < 0.2
    approved = lesson[f"{level}_{person}"][use] >= 0.5
    strength = np.sqrt(np.minimum(lesson[f"{level}_area"][use], MOST))
    return lesson[f"{level}_features"][use], approved, strength / max(strength.sum(), 1e-9)


def together(sets: list[tuple[np.ndarray, ...]]) -> tuple[np.ndarray, ...]:
    return tuple(np.concatenate(part) for part in zip(*sets, strict=True))


def judge(taste: Taste, features: np.ndarray, approved: np.ndarray) -> tuple[float, float]:
    """How often a real mark is ranked above a false one, and the share of wrong suggestions."""
    chance = taste.chance(features)
    return ranked(chance, approved), float(((chance >= 0.5) != approved).mean())


def ranked(score: np.ndarray, approved: np.ndarray) -> float:
    from scipy.stats import rankdata

    yes, no = approved.sum(), (~approved).sum()
    if not yes or not no:
        return np.nan
    return float((rankdata(score)[approved].sum() - yes * (yes + 1) / 2) / (yes * no))


def sizes(lesson: dict, level: str) -> tuple[np.ndarray, np.ndarray]:
    """The area of each mark, and the share of it that is on real damage."""
    use = lesson[f"{level}_outside"] < 0.2
    return lesson[f"{level}_area"][use].astype(float), lesson[f"{level}_real"][use]


def by_painting(job) -> dict[int, list]:
    """Learn from more and more reviewed paintings, and test on paintings from another fold."""
    level, train, test, seed = job
    order = np.random.default_rng(seed).permutation(len(train))
    result = {}
    for count in REVIEWED[1:]:
        taste = first_taste(*together([train[n] for n in order[:count]]))
        result[count] = [judge(taste, *t[:2]) for t in test]
    return result


def in_painting(job) -> dict[int, list]:
    """Answer more and more marks on a new painting, and test on the rest of its marks."""
    level, train, test, seed = job
    rng, start = np.random.default_rng(seed), first_taste(*together(train))
    result = {count: [] for count in ANSWERED}
    for features, approved, _ in test:
        order = rng.permutation(len(approved))
        asked, rest = order[: max(ANSWERED)], order[max(ANSWERED) :]
        if len(order) < ENOUGH or len(np.unique(approved[rest])) < 2:
            continue
        for count in ANSWERED:
            now = asked[:count]
            result[count].append(
                judge(start.after(features[now], approved[now]), features[rest], approved[rest])
            )
    return result


def suggested(job) -> dict[int, list]:
    """Accept every suggestion, after answering a few marks. What is left behind or repainted?"""
    level, train, test, seed = job
    rng, start = np.random.default_rng(seed), first_taste(*together(train))
    result = {count: [] for count in ANSWERED}
    for features, approved, _, area, real in test:
        order = rng.permutation(len(approved))
        for count in ANSWERED:
            now = order[:count]
            chance = start.after(features[now], approved[now]).chance(features)
            chance[now] = approved[now]
            taken = chance >= SUGGEST
            damage, healthy = area * real, area * (1 - real)
            result[count].append([_part(damage, taken), _part(healthy, taken)])
    return result


def _part(area: np.ndarray, taken: np.ndarray) -> float:
    return area[taken].sum() / area.sum() if area.sum() else np.nan


def other_taste(job) -> dict[int, list]:
    """Someone who repairs missing paint but wants every crack left alone.

    Half of the training paintings teach the weights that the app comes with. The person reviews
    paintings from the other half, and is tested on paintings from another fold.
    """
    level, usual, theirs, test, seed = job
    order = np.random.default_rng(seed).permutation(len(theirs))
    start = first_taste(*together(usual))
    result = {}
    for count in (0, 1, 3, 5, 10):
        taste = start
        if count:
            features, approved, strength = together([theirs[n] for n in order[:count]])
            taste = start.after(features, approved, strength * PICKY)
        result[count] = [judge(taste, *t[:2]) for t in test]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Test learning from approvals")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    paths = sorted(MAPS.glob("*.npz"))
    folds = json.loads(SPLIT_PATH.read_text())["folds"]
    fold = np.array([next(n for n, ids in enumerate(folds) if p.stem in ids) for p in paths])
    made_from = MAPS.with_name(MAPS.name + ".made-from.json")
    check_made_from(
        LESSONS, WEIGHTS_DIR / "cutoffs.json", made_from, Path(__file__), analyse, describing, lines
    )
    with Pool(args.workers) as pool:
        learned = pool.map(lessons, paths, chunksize=1)
        results = {"paintings": len(paths)}
        for level in LEVELS:
            sets = [answers(one, level) for one in learned]
            cracks_left = [answers(one, level, "missing_paint") for one in learned]
            whole = [(*s, *sizes(one, level)) for s, one in zip(sets, learned, strict=True)]
            jobs, whole_jobs, picky_jobs = [], [], []
            for seed in range(REPEATS):
                for n in range(len(folds)):
                    train, test = np.flatnonzero(fold != n), np.flatnonzero(fold == n)
                    new = [sets[i] for i in test]
                    jobs.append((level, [sets[i] for i in train], new, seed))
                    whole_jobs.append((level, jobs[-1][1], [whole[i] for i in test], seed))
                    mixed = np.random.default_rng(seed).permutation(train)
                    half = len(mixed) // 2
                    picky_jobs.append(
                        (
                            level,
                            [sets[i] for i in mixed[:half]],
                            [cracks_left[i] for i in mixed[half:]],
                            [cracks_left[i] for i in test],
                            seed,
                        )
                    )
            results[level] = {
                "marks": int(sum(len(s[1]) for s in sets)),
                "wrong if everything is approved": _round(np.mean([1 - s[1].mean() for s in sets])),
                "damage score alone, ranking": _round(
                    np.nanmean([ranked(s[0][:, 4], s[1]) for s in sets])
                ),
                "after reviewing whole paintings": _table(pool.map(by_painting, jobs)),
                "after answering marks on the painting": _table(pool.map(in_painting, jobs)),
                "if every suggestion is accepted": _table(
                    pool.map(suggested, whole_jobs), ("damage repaired", "healthy repainted")
                ),
                "someone who leaves cracks alone": _table(pool.map(other_taste, picky_jobs)),
            }
            print(level, json.dumps(results[level], indent=1), flush=True)
    both = together([answers(one, level) for one in learned for level in LEVELS])
    save_taste(WEIGHTS_DIR / "approvals.npz", first_taste(*both))
    RESULTS.write_text(json.dumps(results, indent=1) + "\n")


def _table(
    runs: list[dict[int, list]], names: tuple[str, str] = ("ranking", "wrong")
) -> dict[int, dict[str, float]]:
    """Averages over the paintings."""
    rows = defaultdict(list)
    for run in runs:
        for count, scores in run.items():
            rows[count] += scores
    return {
        count: dict(zip(names, map(_round, np.nanmean(s, axis=0)), strict=True))
        for count, s in rows.items()
    }


def _round(number: float) -> float:
    return round(float(number), 4)


if __name__ == "__main__":
    main()

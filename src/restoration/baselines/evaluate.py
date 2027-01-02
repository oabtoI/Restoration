"""Score both baselines on all 49 paintings.

    python -m restoration.baselines.evaluate

Each baseline has a few settings and a cut-off above which a pixel counts as damage. For every
test fold they are chosen on the other four folds, so no painting helps choose its own settings.
"""

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from restoration.baselines import unusualness
from restoration.baselines.crack_filter import crack_scores
from restoration.baselines.unusualness import load_model, patch_features, unusual_scores
from restoration.data.artefact import Record, load, read_index
from restoration.labels import (
    BACKGROUND,
    CLASSES,
    CLEAN,
    GROUPS,
    UNGROUPED,
    group_mask,
    group_scored_mask,
)
from restoration.metrics import Counts, paired_bootstrap, tolerant_f1
from restoration.saved import check_made_from
from restoration.splits import SPLIT_PATH, series_of

OUTPUT_DIR = Path("outputs/baselines")
RESULTS_PATH = Path("results/baselines.json")
BINS = 512
METHODS = ("crack_filter", "unusualness")
TARGETS = {"any_damage": tuple(CLASSES), **GROUPS}

CRACK_SETTINGS = [(side, width) for side in (1024, 2048) for width in (7, 15, 31)]
UNUSUAL_SIDES = (518, 1036, 2072)
UNUSUAL_SHARES = (0.01, 0.1, 0.5)
TOLERANT_SIDE, TOLERANCE = 2048, 3  # pixels


def score_maps(image: np.ndarray, model) -> Iterator[tuple[str, str, np.ndarray]]:
    """Every setting of both baselines, as (method, setting, scores from 0 to 1)."""
    for side, width in CRACK_SETTINGS:
        yield "crack_filter", f"side={side},width={width}", crack_scores(image, side, width)
    for side in UNUSUAL_SIDES:
        features = patch_features(model, image, side)
        for share, scores in unusual_scores(features, UNUSUAL_SHARES).items():
            yield "unusualness", f"side={side},share={share}", scores


def to_bins(scores: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Enlarge a score map to the painting's full size and round it to BINS steps."""
    full = cv2.resize(scores, shape[::-1], interpolation=cv2.INTER_LINEAR)
    return np.minimum(full * BINS, BINS - 1).astype(np.int32)


def tally(bins: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Count pixels by damage class (rows) and score (columns).

    The scores for every cut-off follow from this small table, so the full-size maps don't have to
    be kept. The area around the artwork is left out.
    """
    inside = labels != BACKGROUND
    flat = labels[inside].astype(np.int32) * BINS + bins[inside]
    return np.bincount(flat, minlength=(len(CLASSES) + 1) * BINS).reshape(-1, BINS)


def split_table(table: np.ndarray, target: str) -> tuple[np.ndarray, np.ndarray]:
    """Pixels with and without the target damage, by score."""
    wanted = TARGETS[target]
    ignored = () if target == "any_damage" else UNGROUPED
    other = [c for c in (CLEAN, *CLASSES) if c not in wanted and c not in ignored]
    return table[list(wanted)].sum(0), table[other].sum(0)


def counts_at(table: np.ndarray, target: str, cutoff: int) -> Counts:
    damaged, healthy = split_table(table, target)
    return Counts(
        tp=int(damaged[cutoff:].sum()),
        fp=int(healthy[cutoff:].sum()),
        fn=int(damaged[:cutoff].sum()),
    )


def f1_curve(table: np.ndarray, target: str) -> np.ndarray:
    """F1 at every cut-off. All NaN when the painting has none of the target damage."""
    damaged, healthy = split_table(table, target)
    if not damaged.sum():
        return np.full(BINS, np.nan)
    found = damaged[::-1].cumsum()[::-1]
    flagged = found + healthy[::-1].cumsum()[::-1]
    return 2 * found / (flagged + damaged.sum())


def ranking(table: np.ndarray, target: str) -> float:
    """How often a damaged pixel scores higher than a healthy one: 1 is perfect, 0.5 is chance.

    It needs no cut-off, so it shows whether the scores carry any signal at all.
    """
    damaged, healthy = split_table(table, target)
    below = healthy.cumsum() - healthy
    return float((damaged * (below + healthy / 2)).sum() / damaged.sum() / healthy.sum())


def choose(tables: dict[str, np.ndarray], target: str) -> tuple[str, int]:
    """The setting and cut-off with the best average F1. Each table is paintings x classes x bins"""
    best = (-1.0, "", 0)
    for setting, stack in tables.items():
        curves = np.array([f1_curve(table, target) for table in stack])
        average = np.nanmean(curves[~np.isnan(curves[:, 0])], axis=0)
        cutoff = int(average.argmax())
        best = max(best, (float(average[cutoff]), setting, cutoff))
    return best[1], best[2]


def build_tables(paintings: list[Record], folder: Path) -> None:
    """Run both baselines on each painting. Finished paintings are skipped, so it can resume."""
    check_made_from(folder, Path(__file__), unusualness)
    folder.mkdir(parents=True, exist_ok=True)
    todo = [p for p in paintings if not (folder / f"{p.id}.npz").exists()]
    model = load_model() if todo else None
    for done, painting in enumerate(todo, start=1):
        image, labels = load(painting)
        tables = {
            f"{method}/{setting}": tally(to_bins(scores, labels.shape), labels)
            for method, setting, scores in score_maps(image, model)
        }
        partial = folder / f"{painting.id}.partial.npz"
        np.savez_compressed(partial, **tables)
        partial.rename(folder / f"{painting.id}.npz")
        print(f"{done}/{len(todo)} paintings scored", flush=True)


def evaluate(tables: dict[str, dict[str, np.ndarray]], folds: list[list[str]]) -> dict:
    """Choose settings on four folds and test on the fifth, five times."""
    results = {}
    for target in TARGETS:
        results[target] = {}
        for method in METHODS:
            settings = [k for k in next(iter(tables.values())) if k.startswith(f"{method}/")]
            chosen, rows = [], {}
            for fold, test in enumerate(folds):
                train = [i for n, ids in enumerate(folds) if n != fold for i in ids]
                stacks = {s: np.stack([tables[i][s] for i in train]) for s in settings}
                setting, cutoff = choose(stacks, target)
                chosen.append({"setting": setting.split("/")[1], "cutoff": cutoff / BINS})
                for i in test:
                    rows[i] = score_painting(tables[i][setting], target, cutoff)
            results[target][method] = {"chosen_per_fold": chosen, "paintings": rows}
    return results


def score_painting(table: np.ndarray, target: str, cutoff: int) -> dict:
    """Scores for one painting. `flag_everything_f1` is what marking every pixel would get."""
    counts = counts_at(table, target, cutoff)
    has_damage = counts.tp + counts.fn > 0
    total = sum(part.sum() for part in split_table(table, target))
    return {
        "f1": counts.f1 if has_damage else None,
        "iou": counts.iou if has_damage else None,
        "precision": counts.precision if has_damage and counts.tp + counts.fp else None,
        "recall": counts.recall if has_damage else None,
        "ranking": ranking(table, target) if has_damage else None,
        "flagged_share": float((counts.tp + counts.fp) / total),
        "flag_everything_f1": counts_at(table, target, 0).f1 if has_damage else None,
    }


def tolerant_crack_scores(result: dict, folds: list[list[str]], records: dict[str, Record]):
    """Tolerant F1 of the crack filter and of marking everything, averaged over paintings.

    Uses the settings already chosen for each fold. Every painting is compared at the same size, so
    the tolerance means the same thing on each.
    """
    filter_scores, everything_scores, names = [], [], []
    for chosen, test in zip(result["chosen_per_fold"], folds, strict=True):
        side, width = (int(part.split("=")[1]) for part in chosen["setting"].split(","))
        for painting in test:
            if result["paintings"][painting]["f1"] is None:
                continue
            image, labels = load(records[painting])
            found = to_bins(crack_scores(image, side, width), labels.shape)
            found = found >= round(chosen["cutoff"] * BINS)
            scale = min(1.0, TOLERANT_SIDE / max(labels.shape))
            size = [round(n * scale) for n in labels.shape[::-1]]
            labels = cv2.resize(labels, size, interpolation=cv2.INTER_NEAREST)
            found = cv2.resize(found.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
            truth, scored = group_mask(labels, "thin_lines"), group_scored_mask(labels)
            names.append(painting)
            filter_scores.append(tolerant_f1(found, truth, TOLERANCE, scored))
            everything = np.ones_like(found)
            everything_scores.append(tolerant_f1(everything, truth, TOLERANCE, scored))
    gain, low, high = paired_bootstrap(
        np.array(everything_scores), np.array(filter_scores), series=series_of(names)
    )
    return {
        "tolerance": TOLERANCE,
        "long_side": TOLERANT_SIDE,
        "f1": float(np.mean(filter_scores)),
        "flag_everything_f1": float(np.mean(everything_scores)),
        "gain_over_flag_everything": [gain, low, high],
    }


def summarise(rows: dict[str, dict]) -> dict:
    """Averages over the paintings that have the target damage."""
    series = series_of(i for i, r in rows.items() if r["f1"] is not None)
    scored = [r for r in rows.values() if r["f1"] is not None]
    f1 = np.array([r["f1"] for r in scored])
    everything = np.array([r["flag_everything_f1"] for r in scored])
    gain, low, high = paired_bootstrap(everything, f1, series=series)
    clean = [r["flagged_share"] for r in rows.values() if r["f1"] is None]
    return {
        "paintings_with_damage": len(scored),
        "f1": float(f1.mean()),
        "iou": float(np.mean([r["iou"] for r in scored])),
        "recall": float(np.mean([r["recall"] for r in scored])),
        "ranking": float(np.mean([r["ranking"] for r in scored])),
        "flag_everything_f1": float(everything.mean()),
        "gain_over_flag_everything": [gain, low, high],
        "flagged_share_without_damage": float(np.mean(clean)) if clean else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score both baselines")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR, help="where to keep the tables")
    folder = parser.parse_args().output / "tables"
    paintings = [r for r in read_index() if r.is_painting]
    build_tables(paintings, folder)
    tables = {}
    for painting in paintings:
        with np.load(folder / f"{painting.id}.npz") as saved:
            tables[painting.id] = dict(saved)

    folds = json.loads(SPLIT_PATH.read_text())["folds"]
    results = evaluate(tables, folds)
    for target, methods in results.items():
        for method, result in methods.items():
            result["summary"] = summary = summarise(result["paintings"])
            gain, low, high = summary["gain_over_flag_everything"]
            print(
                f"{target:14} {method:13} n={summary['paintings_with_damage']:2} "
                f"ranking {summary['ranking']:.3f}  F1 {summary['f1']:.3f}  "
                f"everything {summary['flag_everything_f1']:.3f}  "
                f"gain {gain:+.3f} ({low:+.3f} to {high:+.3f})"
            )
    cracks = results["thin_lines"]["crack_filter"]
    cracks["tolerant"] = tolerant_crack_scores(cracks, folds, {p.id: p for p in paintings})
    print("Cracks, forgiving small shifts:", cracks["tolerant"])
    RESULTS_PATH.parent.mkdir(exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

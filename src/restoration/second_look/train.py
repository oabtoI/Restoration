"""Teach the second look to tell damage from brushwork, on paintings with hand-drawn damage labels.

    python -m restoration.second_look.train

Each painting is searched by the one damage model that never trained on it, so that the mistakes
the second look learns from are honest ones. Needs scikit-learn. The real damaged paintings from
`splits/real_damage.json` are not used.
"""

import argparse
import json
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

from restoration.app.analyse import GROW, LEVELS, WEIGHTS_DIR, load_networks
from restoration.saved import check_made_from
from restoration.second_look.lines import STANDS_OUT, apart, narrow, slanted
from restoration.second_look.model import KINDS, PAINTED, Trees, near
from restoration.second_look.strokes import at_side, find_strokes
from restoration.splits import SPLIT_PATH, series_of

MAPS = Path("outputs/second_look")
RESULTS = Path("results/second_look.json")
BACKGROUND = 255  # not part of the painting
DAMAGE = (1, 2, 13, 4, 7, 9)  # the ARTeFACT labels for missing paint, cracks and scratches
MOST = 2000  # pixels: a stroke bigger than this doesn't count for more
PARTS = 8


def save_maps() -> None:
    """Search every labelled painting with the damage model that has not seen it."""
    from restoration.baselines import unusualness
    from restoration.baselines.unusualness import load_model
    from restoration.data.artefact import load, read_index
    from restoration.detector import prepare as prepare_module
    from restoration.detector.model import DetailNet
    from restoration.detector.prepare import prepare
    from restoration.detector.train import predict

    backbone, detectors = load_model(), load_networks("detector", DetailNet)
    folds = json.loads(SPLIT_PATH.read_text())["folds"]
    records = {r.id: r for r in read_index()}
    check_made_from(MAPS, WEIGHTS_DIR / "detector.pt", unusualness, prepare_module, SPLIT_PATH)
    MAPS.mkdir(parents=True, exist_ok=True)
    for fold, names in enumerate(folds):
        for name in names:
            path = MAPS / f"{name}.npz"
            if path.exists():
                continue
            ready = prepare(backbone, *load(records[name]))
            scores = predict(detectors[fold], ready)
            unfinished = path.with_suffix(".part")
            with unfinished.open("wb") as file:
                np.savez(
                    file,
                    image=ready.image,
                    labels=ready.labels,
                    **{k: scores[k].astype(np.float16) for k in KINDS},
                )
            unfinished.rename(path)
            print(f"Searched {name}", flush=True)


def read(path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    with np.load(path) as saved:
        image = at_side(saved["image"])
        size = image.shape[1::-1]
        labels = cv2.resize(saved["labels"], size, interpolation=cv2.INTER_NEAREST)
        scores = {k: cv2.resize(saved[k].astype(np.float32), size) for k in KINDS}
    return image, labels, scores


def suspected(scores: dict[str, np.ndarray], cutoffs: dict[str, float]) -> np.ndarray:
    found = np.zeros(scores[KINDS[0]].shape, bool)
    for kind in KINDS:
        brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * GROW[kind] + 1,) * 2)
        found |= cv2.dilate((scores[kind] >= cutoffs[kind]).astype(np.uint8), brush) > 0
    return found


def grown(mask: np.ndarray, radius: int) -> np.ndarray:
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    return cv2.dilate(mask.astype(np.uint8), brush) > 0


def lessons(path: Path, cutoffs: dict[str, float]) -> dict[str, np.ndarray]:
    """Every stroke in the suspected damage of one painting, and whether it really is damage."""
    cv2.setNumThreads(1)
    image, labels, scores = read(path)
    strokes = find_strokes(image, scores, suspected(scores, cutoffs))
    ids = np.arange(1, len(strokes.features) + 1)
    real = grown((labels != 0) & (labels != BACKGROUND), 3).astype(float)
    outside = ndimage.mean((labels == BACKGROUND).astype(float), strokes.map, ids)
    return {
        "features": strokes.features,
        "damage": np.asarray(ndimage.mean(real, strokes.map, ids)) > 0.5,
        "area": np.bincount(strokes.map.ravel(), minlength=len(ids) + 1)[1:],
        "use": np.asarray(outside) < 0.2,
    }


def learn(paintings: list[dict[str, np.ndarray]]):
    from sklearn.ensemble import HistGradientBoostingClassifier

    features, damage, weight = [], [], []
    for p in paintings:
        if not p["use"].any():
            continue
        area = np.minimum(p["area"][p["use"]], MOST)
        features.append(p["features"][p["use"]])
        damage.append(p["damage"][p["use"]])
        weight.append(area / area.sum())  # every painting counts the same
    weight = np.concatenate(weight)
    model = HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.06,
        min_samples_leaf=80,
        l2_regularization=5,
        random_state=0,
        early_stopping=False,
    )
    model.fit(np.vstack(features), np.concatenate(damage), sample_weight=weight / weight.mean())
    return model


def as_trees(model) -> Trees:
    """The same model as plain numbers."""
    trees = [t[0].nodes for t in model._predictors]
    size = max(len(t) for t in trees)

    def table(name: str, kind) -> np.ndarray:
        rows = np.zeros((len(trees), size), kind)
        for row, nodes in zip(rows, trees, strict=True):
            row[: len(nodes)] = nodes[name]
        return rows

    left, right = table("left", np.int32), table("right", np.int32)
    leaf = table("is_leaf", bool)
    here = np.broadcast_to(np.arange(size), leaf.shape)
    return Trees(
        start=float(np.ravel(model._baseline_prediction)[0]),
        feature=table("feature_idx", np.int32),
        cut=table("num_threshold", np.float64),
        left=np.where(leaf, here, left).astype(np.int32),
        right=np.where(leaf, here, right).astype(np.int32),
        value=table("value", np.float64),
    )


def share(mask: np.ndarray, damage: np.ndarray) -> float:
    return (mask & damage).sum() / damage.sum() if damage.sum() > 200 else np.nan


def outcome(job: tuple[Path, np.ndarray], cutoffs: dict[str, float]) -> dict[str, list[float]]:
    """One painting, for each way of working: the shares of healthy paint that is repainted, of
    labelled damage that is repaired, and of the damage that can be seen that is repaired."""
    cv2.setNumThreads(1)
    path, likely = job
    image, labels, scores = read(path)
    painting = labels != BACKGROUND
    found = suspected(scores, cutoffs) & painting
    strokes = find_strokes(image, scores, suspected(scores, cutoffs))
    doubtful = near(strokes.map, likely < PAINTED) & found
    sure = narrow(image, found)
    asked = doubtful | slanted(image, found)
    kept = found & sure & ~asked
    damage = np.isin(labels, DAMAGE)
    healthy = painting & ~grown((labels != 0) & painting, 5)

    # The labels are drawn wider than a crack, so also count only the damage that can be seen.
    seen = damage & (np.abs(apart(image)) > STANDS_OUT)

    def both(mask: np.ndarray) -> list[float]:
        return [(mask & healthy).sum() / healthy.sum(), share(mask, damage), share(mask, seen)]

    return {
        "before": both(found),
        "second look only": both(found & ~doubtful),
        "thin splits only": both(sure),
        "all checks": both(kept),
        "all checks, and a person approves the real damage": both(kept | (asked & ~healthy)),
        "asked about, as a share of all marks": [asked.sum() / max(1, found.sum())],
        "healthy share of what is asked": [(asked & healthy).sum() / max(1, asked.sum())],
    }


def share_out(names: list[str]) -> np.ndarray:
    """Which of the PARTS each painting is in. Panels from one series always share a part."""
    return np.array(series_of(names)) % PARTS


def main() -> None:
    parser = argparse.ArgumentParser(description="Teach the second look")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    save_maps()
    cutoffs = json.loads((WEIGHTS_DIR / "cutoffs.json").read_text())
    paths, saved, results = sorted(MAPS.glob("*.npz")), {}, {"paintings": 0}
    results["paintings"] = len(paths)
    parts = share_out([path.stem for path in paths])
    with Pool(args.workers) as pool:
        for level in LEVELS:
            paintings = pool.map(partial(lessons, cutoffs=cutoffs[level]), paths, chunksize=1)
            likely = [None] * len(paths)
            for part in range(PARTS):  # judge each painting with a model that has not seen it
                trees = as_trees(learn([p for n, p in enumerate(paintings) if parts[n] != part]))
                for n in np.flatnonzero(parts == part):
                    likely[n] = np.where(
                        paintings[n]["use"], trees.damage(paintings[n]["features"]), 1
                    )
            jobs = list(zip(paths, likely, strict=True))
            outcomes = pool.map(partial(outcome, cutoffs=cutoffs[level]), jobs, chunksize=1)
            results[level] = {
                way: [round(float(v), 4) for v in np.nanmean([o[way] for o in outcomes], axis=0)]
                for way in outcomes[0]
            }
            print(level, json.dumps(results[level], indent=1), flush=True)
            final = as_trees(learn(paintings))
            saved |= {f"{level}_{k}": v for k, v in vars(final).items()}
    np.savez_compressed(WEIGHTS_DIR / "second_look.npz", **saved)
    RESULTS.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()

"""Save pictures of the paintings each baseline handles worst.

    python -m restoration.baselines.failures

Run restoration.baselines.evaluate first. The pictures stay in outputs/, outside git, because the
source images may carry their own terms.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from restoration.baselines.crack_filter import crack_scores
from restoration.baselines.evaluate import BINS, OUTPUT_DIR, RESULTS_PATH, to_bins
from restoration.baselines.unusualness import load_model, patch_features, unusual_scores
from restoration.data.artefact import load, read_index
from restoration.labels import group_mask, group_scored_mask
from restoration.splits import SPLIT_PATH

PAIRS = {"crack_filter": "thin_lines", "unusualness": "missing_paint"}
HEIGHT = 900
CORRECT, FALSE_ALARM, MISSED = (40, 200, 90), (255, 60, 60), (60, 130, 255)


def worst(paintings: dict[str, dict], count: int) -> list[str]:
    """Paintings where the baseline loses most to simply marking everything as damaged."""
    scored = {i: r for i, r in paintings.items() if r["f1"] is not None}
    return sorted(scored, key=lambda i: scored[i]["f1"] - scored[i]["flag_everything_f1"])[:count]


def score_map(method: str, setting: str, image: np.ndarray) -> np.ndarray:
    """Repeat one setting, written as in the results file, such as "side=1024,width=7"."""
    values = dict(part.split("=") for part in setting.split(","))
    side = int(values["side"])
    if method == "crack_filter":
        return crack_scores(image, side, int(values["width"]))
    share = float(values["share"])
    return unusual_scores(patch_features(load_model(), image, side), (share,))[share]


def compare(image: np.ndarray, found: np.ndarray, truth: np.ndarray, scored: np.ndarray):
    """The painting beside the same painting coloured by what was found, missed or wrong."""
    # Colour at full size, then shrink, so thin lines fade instead of disappearing.
    marked = image.copy()
    for mask, colour in (
        (found & truth, CORRECT),
        (found & ~truth, FALSE_ALARM),
        (~found & truth, MISSED),
    ):
        marked[mask & scored] = colour
    size = (round(HEIGHT * image.shape[1] / image.shape[0]), HEIGHT)
    return np.hstack([cv2.resize(p, size, interpolation=cv2.INTER_AREA) for p in (image, marked)])


def main() -> None:
    parser = argparse.ArgumentParser(description="Save pictures of the worst failures")
    parser.add_argument("--count", type=int, default=4, help="pictures for each baseline")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "failures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results = json.loads(RESULTS_PATH.read_text())
    folds = json.loads(SPLIT_PATH.read_text())["folds"]
    records = {r.id: r for r in read_index()}
    print("Green: found. Red: false alarm. Blue: missed.")
    for method, target in PAIRS.items():
        result = results[target][method]
        for rank, painting in enumerate(worst(result["paintings"], args.count), start=1):
            fold = next(n for n, ids in enumerate(folds) if painting in ids)
            chosen = result["chosen_per_fold"][fold]
            image, labels = load(records[painting])
            scores = score_map(method, chosen["setting"], image)
            found = to_bins(scores, labels.shape) >= round(chosen["cutoff"] * BINS)
            picture = compare(image, found, group_mask(labels, target), group_scored_mask(labels))
            path = args.output / f"{method}-{rank}-{painting}.jpg"
            cv2.imwrite(str(path), picture[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
            f1 = result["paintings"][painting]["f1"]
            print(f"{path}  F1 {f1:.3f}")


if __name__ == "__main__":
    main()

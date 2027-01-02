"""Save pictures of what a trained detector found on paintings it never saw.

    python -m restoration.detector.pictures detail_net

Shows the best, middle and worst painting for each damage group. The pictures stay in outputs/,
outside git, because the source images may carry their own terms.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from restoration.baselines.evaluate import BINS, to_bins
from restoration.baselines.failures import compare
from restoration.detector.evaluate import RESULTS_DIR
from restoration.detector.model import NETWORKS
from restoration.detector.prepare import read_prepared
from restoration.detector.train import RUNS_DIR, cache_for, predict, read_run
from restoration.labels import GROUPS, group_mask, group_scored_mask
from restoration.splits import SPLIT_PATH


def main() -> None:
    parser = argparse.ArgumentParser(description="Save pictures of detected damage")
    parser.add_argument("run", help="run folder, such as detail_net")
    parser.add_argument("--network", choices=NETWORKS, help="only for runs without run.json")
    args = parser.parse_args()
    results = json.loads((RESULTS_DIR / f"{args.run}.json").read_text())
    folds = json.loads(SPLIT_PATH.read_text())["folds"]
    network, backbone = read_run(args.run, args.network)
    folder = Path("outputs/detector/pictures") / args.run
    folder.mkdir(parents=True, exist_ok=True)
    print("Green: found. Red: false alarm. Blue: missed.")
    for group in GROUPS:
        scores = {i: r["f1"] for i, r in results[group]["paintings"].items() if r["f1"] is not None}
        ordered = sorted(scores, key=scores.get)
        picks = {"worst": ordered[0], "middle": ordered[len(ordered) // 2], "best": ordered[-1]}
        for name, painting in picks.items():
            fold = next(n for n, ids in enumerate(folds) if painting in ids)
            model = NETWORKS[network]()
            model.load_state_dict(torch.load(RUNS_DIR / args.run / f"fold{fold}.pt"))
            ready = read_prepared(painting, cache_for(backbone))
            bins = to_bins(predict(model.eval(), ready)[group], ready.labels.shape)
            found = bins >= round(results[group]["cutoff_per_fold"][fold] * BINS)
            truth, scored = group_mask(ready.labels, group), group_scored_mask(ready.labels)
            picture = compare(ready.image, found, truth, scored)
            path = folder / f"{group}-{name}-{painting}.jpg"
            cv2.imwrite(str(path), np.ascontiguousarray(picture[..., ::-1]))
            print(f"{path}  F1 {scores[painting]:.3f}")


if __name__ == "__main__":
    main()

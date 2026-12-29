"""Does a DINOv2 that has studied paintings find damage better?

    python -m restoration.backbone.compare original paintings

Expects runs named original_0, original_1, ... and the same for paintings, one for each random
start. Each painting's scores are averaged over the starts, so luck in training matters less.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from restoration.detector.evaluate import gain, score_run
from restoration.detector.model import OUTPUTS
from restoration.detector.train import RUNS_DIR
from restoration.splits import SPLIT_PATH

RESULTS_PATH = Path("results/backbone.json")
SCORES = ("f1", "ranking")


def average(runs: list[dict]) -> dict:
    """The average scores of each painting. None stays None, because it means "no such damage"."""
    paintings = {}
    for name, first in runs[0]["paintings"].items():
        rows = [run["paintings"][name] for run in runs]
        paintings[name] = {
            s: None if first[s] is None else float(np.mean([row[s] for row in rows]))
            for s in SCORES
        }
    return {"paintings": paintings}


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two versions of DINOv2")
    parser.add_argument("before")
    parser.add_argument("after")
    args = parser.parse_args()
    folds = json.loads(SPLIT_PATH.read_text())["folds"]
    scored = {
        name: [score_run(path, folds) for path in sorted(RUNS_DIR.glob(f"{name}_[0-9]"))]
        for name in (args.before, args.after)
    }
    results = {}
    for output in OUTPUTS:
        before, after = (average([run[output] for run in runs]) for runs in scored.values())
        results[output] = {"paintings": {args.before: before, args.after: after}, "gain": {}}
        for score in SCORES:
            change = gain(before, after, score)
            means = [
                np.mean([r[score] for r in v["paintings"].values() if r[score] is not None])
                for v in (before, after)
            ]
            results[output]["gain"][score] = change
            print(
                f"{output:14} {score:8} {means[0]:.3f} -> {means[1]:.3f}   "
                f"change {change[0]:+.3f} ({change[1]:+.3f} to {change[2]:+.3f})"
            )
    RESULTS_PATH.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()

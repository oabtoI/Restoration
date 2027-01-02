"""Score trained detectors on paintings they never saw, against the baselines.

    python -m restoration.detector.evaluate patch_head detail_net

Run restoration.detector.train for each of them first.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from restoration.baselines.evaluate import (
    BINS,
    RESULTS_PATH,
    choose,
    score_painting,
    split_table,
    summarise,
)
from restoration.detector.model import OUTPUTS
from restoration.detector.train import RUNS_DIR
from restoration.metrics import paired_bootstrap
from restoration.splits import SPLIT_PATH, series_of

RESULTS_DIR = Path("results")


def score_run(folder: Path, folds: list[list[str]]) -> dict:
    """Choose cut-offs on the paintings kept for that, then score the test paintings."""
    results = {output: {"cutoff_per_fold": [], "paintings": {}} for output in OUTPUTS}
    for fold, test in enumerate(folds):
        with np.load(folder / f"fold{fold}.npz") as saved:
            tables = dict(saved)
        for output, result in results.items():
            tune = [t for k, t in tables.items() if k.startswith("tune/") and k.endswith(output)]
            cutoff = choose_cutoff(tune, output)
            result["cutoff_per_fold"].append(cutoff / BINS)
            for painting in test:
                table = tables[f"test/{painting}/{output}"]
                result["paintings"][painting] = score_painting(table, output, cutoff)
    for result in results.values():
        result["summary"] = summarise(result["paintings"])
    return results


def choose_cutoff(tables: list[np.ndarray], output: str) -> int:
    """The cut-off with the best average F1, or one half if no painting has this damage."""
    if not any(split_table(table, output)[0].sum() for table in tables):
        return BINS // 2
    return choose({"": np.stack(tables)}, output)[1]


def sensitive_cutoff(tables: list[np.ndarray], output: str) -> int:
    """The cut-off with the best average F2, which counts a miss as worse than a false alarm."""
    curves = []
    for table in tables:
        damaged, healthy = split_table(table, output)
        if damaged.sum():
            found = damaged[::-1].cumsum()[::-1]
            flagged = found + healthy[::-1].cumsum()[::-1]
            curves.append(5 * found / (flagged + 4 * damaged.sum()))
    return int(np.mean(curves, axis=0).argmax()) if curves else BINS // 2


def gain(before: dict, after: dict, score: str = "f1") -> tuple[float, float, float]:
    """Average gain on the same paintings, with a 95% range."""
    ids = [i for i, row in before["paintings"].items() if row["f1"] is not None]
    lists = [[r["paintings"][i][score] for i in ids] for r in (before, after)]
    return paired_bootstrap(*np.array(lists, dtype=float), series=series_of(ids))


def main() -> None:
    parser = argparse.ArgumentParser(description="Score trained detectors")
    parser.add_argument("runs", nargs="+", help="run folders, such as detail_net")
    args = parser.parse_args()
    folds = json.loads(SPLIT_PATH.read_text())["folds"]
    baselines = json.loads(RESULTS_PATH.read_text())
    scored = {run: score_run(RUNS_DIR / run, folds) for run in args.runs}
    for output in OUTPUTS:
        rivals = {**baselines[output], **{run: s[output] for run, s in scored.items()}}
        print(f"\n{output}")
        for name, result in rivals.items():
            s = result["summary"]
            line = f"  {name:22} ranking {s['ranking']:.3f}  F1 {s['f1']:.3f}  IoU {s['iou']:.3f}"
            if name in scored:
                for rival in ("crack_filter", *args.runs[: args.runs.index(name)]):
                    average, low, high = gain(rivals[rival], result)
                    line += f"  vs {rival} {average:+.3f} ({low:+.3f} to {high:+.3f})"
                    result.setdefault("gain_over", {})[rival] = [average, low, high]
            print(line)
        print(f"  {'marking everything':22} F1 {s['flag_everything_f1']:.3f}")
    for run, result in scored.items():
        (RESULTS_DIR / f"{run}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

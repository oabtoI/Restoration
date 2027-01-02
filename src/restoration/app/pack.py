"""Pack the trained models into the app, so it works without training anything.

    python -m restoration.app.pack detail_net_healthy

The five detectors, one from each fold, are kept and their maps averaged. There are two sets of
cut-offs. The thorough ones count a miss as worse than a false alarm. The careful ones start from
those that scored best on damaged paintings, and are raised until healthy ones are nearly silent.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from restoration.app.analyse import CLEAR_LINES, FADED, WEIGHTS_DIR, WORN
from restoration.baselines.evaluate import BINS
from restoration.cracks.practice import WORK_DIR as CRACKS_DIR
from restoration.detector.evaluate import sensitive_cutoff
from restoration.detector.false_alarms import ALLOWED, load_run
from restoration.detector.healthy import LIST_PATH, read_healthy
from restoration.detector.specks import RUN_DIR as SPECKS_DIR
from restoration.detector.train import RUNS_DIR, predict
from restoration.haze.model import RUN_DIR as HAZE_DIR
from restoration.labels import BACKGROUND
from restoration.varnish.model import RUN_DIR as VARNISH_DIR
from restoration.wear.model import RUN_DIR as WEAR_DIR

HAZE_CUTOFFS = {"careful": 0.4, "thorough": 0.25}
WEAR_CUTOFFS = {"careful": 0.4, "thorough": 0.25}
SPECK_CUTOFFS = {"careful": 0.5, "thorough": 0.3}
CLEAR_CUTOFFS = {"careful": 0.8, "thorough": 0.178}  # chosen on ARTeFACT's labelled paintings


def average_scores(models: list, painting) -> dict[str, np.ndarray]:
    maps = [predict(model, painting) for model in models]
    return {name: np.mean([m[name] for m in maps], axis=0) for name in maps[0]}


def careful(models: list, output: str, usual: float) -> float:
    counts = np.zeros(BINS)
    for number in json.loads(LIST_PATH.read_text())["choose"]:
        painting = read_healthy(number, False)
        scores = average_scores(models, painting)[output][painting.labels != BACKGROUND]
        counts += np.histogram(scores, BINS, (0, 1))[0] / scores.size
    flagged = counts[::-1].cumsum()[::-1] / counts.sum()
    return max(usual, float(np.flatnonzero(flagged <= ALLOWED)[0]) / BINS)


def thorough(run: str, output: str) -> float:
    """The average over the folds, each chosen on the paintings that fold kept for it."""
    cutoffs = []
    for path in sorted((RUNS_DIR / run).glob("fold*.npz")):
        with np.load(path) as saved:
            tables = [
                saved[name]
                for name in saved.files
                if name.startswith("tune/") and name.endswith(f"/{output}")
            ]
        cutoffs.append(sensitive_cutoff(tables, output) / BINS)
    return float(np.mean(cutoffs))


def main() -> None:
    parser = argparse.ArgumentParser(description="Put trained models into the app")
    parser.add_argument("detector", help="run folder, such as detail_net_healthy")
    run = parser.parse_args().detector
    WEIGHTS_DIR.mkdir(exist_ok=True)
    detectors = load_run(run)
    save("detector", [model.state_dict() for model in detectors])
    folders = {"specks": SPECKS_DIR, "varnish": VARNISH_DIR, "haze": HAZE_DIR, "wear": WEAR_DIR}
    folders["cracks"] = CRACKS_DIR
    for name, folder in folders.items():
        save(name, [torch.load(path) for path in sorted(folder.glob("seed*.pt"))])
    results = json.loads(Path(f"results/{run}.json").read_text())
    usual = {
        o: float(np.mean(results[o]["cutoff_per_fold"])) for o in ("missing_paint", "thin_lines")
    }
    cutoffs = {
        "careful": {o: round(careful(detectors, o, cutoff), 3) for o, cutoff in usual.items()},
        "thorough": {o: round(thorough(run, o), 3) for o in usual},
    }
    for level, cutoff in SPECK_CUTOFFS.items():
        cutoffs[level]["specks"] = cutoff
        cutoffs[level][FADED] = HAZE_CUTOFFS[level]
        cutoffs[level][WORN] = WEAR_CUTOFFS[level]
        cutoffs[level][CLEAR_LINES] = CLEAR_CUTOFFS[level]
    (WEIGHTS_DIR / "cutoffs.json").write_text(json.dumps(cutoffs) + "\n")
    print(cutoffs)


def save(name: str, weights: list[dict]) -> None:
    """Half precision: half the file size, and no visible difference in the maps."""
    small = [{k: v.half() for k, v in model.items()} for model in weights]
    torch.save(small, WEIGHTS_DIR / f"{name}.pt")


if __name__ == "__main__":
    main()

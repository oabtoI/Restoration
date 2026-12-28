"""Pack the trained models into the app, so it works without training anything.

    python -m restoration.app.pack detail_net_healthy

The five detectors, one from each fold, are kept and their maps averaged. The cut-off for missing
paint is the careful one: it is raised until healthy paintings are nearly silent.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from restoration.app.analyse import WEIGHTS_DIR
from restoration.baselines.evaluate import BINS
from restoration.detector.false_alarms import ALLOWED, load_run
from restoration.detector.healthy import LIST_PATH, read_healthy
from restoration.detector.specks import RUN_DIR as SPECKS_DIR
from restoration.detector.train import predict
from restoration.labels import BACKGROUND
from restoration.varnish.model import RUN_DIR as VARNISH_DIR

SPECK_CUTOFF = 0.5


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Put trained models into the app")
    parser.add_argument("detector", help="run folder, such as detail_net_healthy")
    run = parser.parse_args().detector
    WEIGHTS_DIR.mkdir(exist_ok=True)
    detectors = load_run(run)
    save("detector", [model.state_dict() for model in detectors])
    for name, folder in (("specks", SPECKS_DIR), ("varnish", VARNISH_DIR)):
        save(name, [torch.load(path) for path in sorted(folder.glob("seed*.pt"))])
    results = json.loads(Path(f"results/{run}.json").read_text())
    usual = {
        o: float(np.mean(results[o]["cutoff_per_fold"])) for o in ("missing_paint", "thin_lines")
    }
    cutoffs = {o: round(careful(detectors, o, cutoff), 3) for o, cutoff in usual.items()}
    cutoffs["specks"] = SPECK_CUTOFF
    (WEIGHTS_DIR / "cutoffs.json").write_text(json.dumps(cutoffs) + "\n")
    print(cutoffs)


def save(name: str, weights: list[dict]) -> None:
    """Half precision: half the file size, and no visible difference in the maps."""
    small = [{k: v.half() for k, v in model.items()} for model in weights]
    torch.save(small, WEIGHTS_DIR / f"{name}.pt")


if __name__ == "__main__":
    main()

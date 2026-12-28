"""How often does a detector call healthy paint damaged?

    python -m restoration.detector.false_alarms detail_net detail_net_healthy

Uses 50 well-kept Met paintings that no detector has trained on, by artists it hasn't seen. Each is
tested as it is, where anything flagged is a false alarm, and again with real missing paint copied
onto it, to check that fewer alarms doesn't just mean finding less. The copied paint comes from
ARTeFACT paintings that the model being tested never saw either.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from restoration.baselines.evaluate import BINS, score_painting
from restoration.detector.healthy import LIST_PATH, donor_fold, read_healthy
from restoration.detector.model import NETWORKS
from restoration.detector.train import RUNS_DIR, predict
from restoration.labels import BACKGROUND
from restoration.metrics import paired_bootstrap
from restoration.splits import SPLIT_PATH

RESULTS_PATH = Path("results/false_alarms.json")
OUTPUT = "missing_paint"
ALLOWED = 0.003  # the careful cut-off may flag this share of the healthy paintings kept for it


def load_run(run: str, network: str = "detail_net") -> list[torch.nn.Module]:
    models = []
    for path in sorted((RUNS_DIR / run).glob("fold*.pt")):
        model = NETWORKS[network]()
        model.load_state_dict(torch.load(path))
        models.append(model.eval())
    return models


def careful_cutoff(model: torch.nn.Module, usual: float) -> float:
    """The lowest cut-off, no lower than the usual one, that nearly silences healthy paintings."""
    counts = np.zeros(BINS)
    for number in json.loads(LIST_PATH.read_text())["choose"]:
        painting = read_healthy(number, False)
        scores = predict(model, painting)[OUTPUT][painting.labels != BACKGROUND]
        counts += np.histogram(scores, BINS, (0, 1))[0] / scores.size
    flagged = counts[::-1].cumsum()[::-1] / counts.sum()  # share at or above each cut-off
    quiet = np.flatnonzero(flagged <= ALLOWED)
    return max(usual, float(quiet[0]) / BINS if len(quiet) else 1.0)


def grade_run(run: str) -> dict:
    usual = json.loads(Path(f"results/{run}.json").read_text())[OUTPUT]["cutoff_per_fold"]
    models = load_run(run)
    cutoffs = {
        "usual": usual,
        "careful": [careful_cutoff(*pair) for pair in zip(models, usual, strict=True)],
    }
    rows = {setting: {"flagged": [], "found": [], "overlap": []} for setting in cutoffs}
    for position, number in enumerate(json.loads(LIST_PATH.read_text())["test"]):
        fold = donor_fold("test", position)
        clean, patched = (read_healthy(number, version) for version in (False, True))
        clean_scores = predict(models[fold], clean)[OUTPUT][clean.labels != BACKGROUND]
        patched_scores = predict(models[fold], patched)[OUTPUT]
        truth, scored = patched.labels == 1, patched.labels != BACKGROUND
        count, names = cv2.connectedComponents(truth.astype(np.uint8))
        area = np.bincount(names.ravel(), minlength=count)
        for setting, cutoff in cutoffs.items():
            hit = (patched_scores >= cutoff[fold]) & scored
            covered = np.bincount(names[hit], minlength=count) / area
            holes = area[1:] >= 50
            row = rows[setting]
            row["flagged"].append(float((clean_scores >= cutoff[fold]).mean()))
            row["found"].append(
                float((covered[1:][holes] >= 0.5).mean()) if holes.any() else np.nan
            )
            row["overlap"].append(float((hit & truth).sum() / (hit | truth).sum()))
    folds = json.loads(SPLIT_PATH.read_text())["folds"]
    for setting, cutoff in cutoffs.items():
        rows[setting]["cutoff_per_fold"] = [round(c, 3) for c in cutoff]
        rows[setting]["artefact_f1"] = []
        for fold, ids in enumerate(folds):
            with np.load(RUNS_DIR / run / f"fold{fold}.npz") as saved:
                for painting in ids:
                    table = saved[f"test/{painting}/{OUTPUT}"]
                    f1 = score_painting(table, OUTPUT, round(cutoff[fold] * BINS))["f1"]
                    rows[setting]["artefact_f1"].append(np.nan if f1 is None else f1)
    return rows


def summary(rows: dict) -> dict:
    flagged = np.array(rows["flagged"])
    return {
        "healthy_paint_flagged_percent": round(100 * float(flagged.mean()), 2),
        "typical_painting_percent": round(100 * float(np.median(flagged)), 2),
        "worst_painting_percent": round(100 * float(flagged.max()), 2),
        "copied_holes_found_percent": round(100 * float(np.nanmean(rows["found"])), 1),
        "copied_damage_overlap": round(float(np.mean(rows["overlap"])), 3),
        "artefact_f1": round(float(np.nanmean(rows["artefact_f1"])), 3),
        "cutoff_per_fold": rows["cutoff_per_fold"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure false alarms on healthy paintings")
    parser.add_argument("runs", nargs="+")
    runs = parser.parse_args().runs
    rows = {run: grade_run(run) for run in runs}
    results = {run: {s: summary(r) for s, r in by.items()} for run, by in rows.items()}
    for run in runs[1:]:
        for setting in ("usual", "careful"):
            before, after = rows[runs[0]]["usual"], rows[run][setting]
            results[run][setting][f"change_from_{runs[0]}_usual"] = {
                score: [round(v, 4) for v in paired_bootstrap(before[score], after[score])]
                for score in ("flagged", "found", "overlap", "artefact_f1")
            }
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

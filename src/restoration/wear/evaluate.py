"""Test the worn paint repair on wear we made ourselves, where the original paint is known.

    python -m restoration.wear.evaluate --group test

Lays wear over Met paintings the model never saw. The app finds it by itself and repairs what it
found. It is compared with doing nothing, and with filling the worn area from around it (LaMa, which
is told the exact outline). Untouched paintings show how often sound paint is called worn. Settings
may be chosen on "choose". "test" is only for the final score.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np

from restoration.app.analyse import LOOK, Marks, add_worn
from restoration.app.pack import WEAR_CUTOFFS
from restoration.baselines.unusualness import load_model, patch_features
from restoration.haze.evaluate import _range
from restoration.repair.fill import fill
from restoration.repair.recolour import recolour
from restoration.varnish.colour import delta_e, to_lab
from restoration.varnish.paintings import read_group
from restoration.wear.areas import find_areas
from restoration.wear.colour import add_wear, random_grey, random_wear
from restoration.wear.model import guess_wear, load_models

RESULTS_PATH = Path("results/wear.json")
PICTURE_PATH = Path("outputs/wear/known_answers.jpg")
VISIBLE = 0.1  # wear that counts as part of the worn area
REPAIRS = 40
MOST_WORN = 0.6  # share of the painting. Beyond this there is too little clean paint to learn from


def practice_wear(shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    while True:
        strength = random_wear(shape, rng)
        if 0.03 < (strength > VISIBLE).mean() < MOST_WORN:
            return strength


def marked(strength: np.ndarray, areas: np.ndarray, level: str) -> np.ndarray:
    nothing = Marks([], np.zeros(strength.shape, np.int32))
    return add_worn(nothing, strength, areas, WEAR_CUTOFFS[level]).worn > 0


def shading_kept(result: np.ndarray, real: np.ndarray, patch: np.ndarray) -> float:
    """How well broad light and dark follow the real painting. 1 is a perfect match."""
    broad = [cv2.GaussianBlur(lab[..., 0], (0, 0), 6)[patch] for lab in (result, real)]
    return float(np.corrcoef(*broad)[0, 1])


def repair_one(job: tuple) -> tuple[dict, dict, np.ndarray]:
    cv2.setNumThreads(1)
    painting, seen, strength, guess, features, where = job
    patch = strength > VISIBLE
    results = {
        "left_as_it_is": seen,
        "fill_patch": fill(seen, patch),
        "recolour": recolour(seen, where, guess, features).picture,
    }
    real, labs = to_lab(painting), {n: to_lab(r) for n, r in results.items()}
    error = {n: float(delta_e(lab[patch], real[patch]).mean()) for n, lab in labs.items()}
    shading = {n: shading_kept(lab, real, patch) for n, lab in labs.items()}
    row = [cv2.resize(p, (280, 280), interpolation=3) for p in (*results.values(), painting)]
    return error, shading, np.hstack(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score repairs of worn paint")
    parser.add_argument("--group", choices=("choose", "test"), default="choose")
    group = parser.parse_args().group
    models, backbone = load_models(), load_model()
    found = {level: {"wear_found": [], "false_alarm": []} for level in WEAR_CUTOFFS}
    jobs = []
    for number, painting in read_group(group).items():
        rng = np.random.default_rng([11, number])
        strength = practice_wear(painting.shape[:2], rng)
        seen = add_wear(painting, strength, random_grey(rng), rng)
        guess, features = guess_wear(models, backbone, seen), patch_features(backbone, seen, LOOK)
        areas = find_areas(features, strength.shape)
        clear_guess = guess_wear(models, backbone, painting)
        for level, f in found.items():
            f["false_alarm"].append(float(marked(clear_guess, areas, level).mean()))
            where = marked(guess, areas, level)  # ends with the last level, thorough
            f["wear_found"].append(float(strength[where].sum() / strength.sum()))
        if len(jobs) < REPAIRS:
            jobs.append((painting, seen, strength, guess, features, where))
    # Fresh processes, because PyTorch and OpenCV can hang in copied ones.
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        errors, shadings, rows = zip(*pool.map(repair_one, jobs), strict=True)
    error = {n: [e[n] for e in errors] for n in errors[0]}
    summary = {
        "paintings_repaired": len(errors),
        "colour_error": {n: round(float(np.mean(e)), 2) for n, e in error.items()},
        "better_than_leaving_it": _range(error["left_as_it_is"], error["recolour"]),
        "better_than_filling": _range(error["fill_patch"], error["recolour"]),
        "paintings_improved": round(
            float(np.mean(np.array(error["recolour"]) < error["left_as_it_is"])), 3
        ),
        "shading_kept": {
            n: round(float(np.median([s[n] for s in shadings])), 3) for n in shadings[0]
        },
        "paintings_searched": len(found["careful"]["wear_found"]),
        "finding": {
            level: {
                "wear_found": round(float(np.mean(f["wear_found"])), 3),
                "clear_paintings_with_a_false_alarm": round(
                    float(np.mean(np.array(f["false_alarm"]) > 0)), 3
                ),
                "clear_paint_called_worn": round(float(np.mean(f["false_alarm"])), 4),
            }
            for level, f in found.items()
        },
    }
    print(json.dumps(summary, indent=2))
    PICTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(PICTURE_PATH), np.vstack(rows[:10])[..., ::-1])
    if group == "test":
        RESULTS_PATH.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()

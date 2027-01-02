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
from restoration.repair.rubbed import repair_worn
from restoration.varnish.colour import delta_e, to_lab
from restoration.varnish.paintings import read_group
from restoration.wear.areas import find_areas, join_background
from restoration.wear.colour import add_wear, random_grey, random_wear, rub_through
from restoration.wear.model import guess_wear, load_models

RESULTS_PATH = Path("results/wear.json")
PICTURES = Path("outputs/wear")
KINDS = ("grey", "rubbed")  # a grey, grainy layer, and paint rubbed off along the canvas threads
VISIBLE = 0.1  # wear that counts as part of the worn area
REPAIRS = 40
MOST_WORN = 0.6  # share of the painting. Beyond this there is too little clean paint to learn from


def practice_wear(shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    while True:
        strength = random_wear(shape, rng)
        if 0.03 < (strength > VISIBLE).mean() < MOST_WORN:
            return strength


def marked(strength: np.ndarray, areas: np.ndarray, level: str) -> np.ndarray:
    """What the app marks as worn, with the areas behind the subject joined as it does."""
    areas, behind = join_background(areas)
    nothing = Marks([], np.zeros(strength.shape, np.int32))
    return add_worn(nothing, strength, areas, WEAR_CUTOFFS[level], behind).worn > 0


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
        "this_repair": repair_worn(seen, where, guess, features).picture,
    }
    real, labs = to_lab(painting), {n: to_lab(r) for n, r in results.items()}
    error = {n: float(delta_e(lab[patch], real[patch]).mean()) for n, lab in labs.items()}
    shading = {n: shading_kept(lab, real, patch) for n, lab in labs.items()}
    row = [cv2.resize(p, (280, 280), interpolation=3) for p in (*results.values(), painting)]
    return error, shading, np.hstack(row)


def compare(jobs: list[tuple], picture: Path) -> dict:
    # Fresh processes, because PyTorch and OpenCV can hang in copied ones.
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        errors, shadings, rows = zip(*pool.map(repair_one, jobs), strict=True)
    picture.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(picture), np.vstack(rows[:10])[..., ::-1])
    error = {n: [e[n] for e in errors] for n in errors[0]}
    return {
        "paintings_repaired": len(errors),
        "colour_error": {n: round(float(np.mean(e)), 2) for n, e in error.items()},
        "better_than_leaving_it": _range(error["left_as_it_is"], error["this_repair"]),
        "better_than_filling": _range(error["fill_patch"], error["this_repair"]),
        "paintings_improved": round(
            float(np.mean(np.array(error["this_repair"]) < error["left_as_it_is"])), 3
        ),
        "shading_kept": {
            n: round(float(np.median([s[n] for s in shadings])), 3) for n in shadings[0]
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score repairs of worn paint")
    parser.add_argument("--group", choices=("choose", "test"), default="choose")
    parser.add_argument("--paintings", type=int, help="stop after this many, for a quick look")
    args = parser.parse_args()
    models, backbone = load_models(), load_model()
    found = {level: {kind: [] for kind in KINDS} | {"alarm": []} for level in WEAR_CUTOFFS}
    jobs: dict[str, list[tuple]] = {kind: [] for kind in KINDS}
    for number, painting in list(read_group(args.group).items())[: args.paintings]:
        rng = np.random.default_rng([11, number])
        strength = practice_wear(painting.shape[:2], rng)
        for kind in KINDS:
            if kind == "grey":
                seen = add_wear(painting, strength, random_grey(rng), rng)
            else:
                strength = strength * 0.7  # as in the practice pictures, some paint is left
                seen = rub_through(painting, strength, rng)
            guess, features = (
                guess_wear(models, backbone, seen),
                patch_features(backbone, seen, LOOK),
            )
            areas = find_areas(features, strength.shape)
            for level, f in found.items():
                where = marked(guess, areas, level)  # ends with the last level, thorough
                f[kind].append(float(strength[where].sum() / strength.sum()))
            if len(jobs[kind]) < REPAIRS:
                jobs[kind].append((painting, seen, strength, guess, features, where))
        areas = find_areas(patch_features(backbone, painting, LOOK), strength.shape)
        clear_guess = guess_wear(models, backbone, painting)
        for level, f in found.items():
            f["alarm"].append(float(marked(clear_guess, areas, level).mean()))
    summary = {
        "paintings_searched": len(found["careful"]["alarm"]),
        "finding": {
            level: {f"{kind}_wear_found": round(float(np.mean(f[kind])), 3) for kind in KINDS}
            | {
                "clear_paintings_with_a_false_alarm": round(
                    float(np.mean(np.array(f["alarm"]) > 0)), 3
                ),
                "clear_paint_called_worn": round(float(np.mean(f["alarm"])), 4),
            }
            for level, f in found.items()
        },
    }
    print(json.dumps(summary, indent=2), flush=True)
    for kind in KINDS:
        summary[kind] = compare(jobs[kind], PICTURES / f"known_answers_{kind}.jpg")
    print(json.dumps(summary, indent=2))
    if args.group == "test" and args.paintings is None:
        RESULTS_PATH.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()

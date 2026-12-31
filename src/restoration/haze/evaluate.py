"""Test the faded patch repair on haze we made ourselves, where the original paint is known.

    python -m restoration.haze.evaluate --group test

Lays haze and dark cracks over Met paintings the model never saw, then repairs them in three ways:
filling only the cracks, filling the whole patch, and lifting the haze first. All three are told
where the cracks are, but only the lifting has to work out the haze by itself. The filling gets the
exact outline of the patch, so it has the advantage. Untouched paintings show how often clear paint
is taken for haze. Settings may be chosen on "choose". "test" is only for the final score.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np

from restoration.app.analyse import FADED, Marks, add_faded
from restoration.app.pack import HAZE_CUTOFFS
from restoration.baselines.unusualness import load_model
from restoration.haze.colour import add_cracks, add_haze, random_colour, random_haze
from restoration.haze.model import guess_haze, load_models
from restoration.metrics import paired_bootstrap
from restoration.repair.evaluate import roughness
from restoration.repair.fill import fill
from restoration.repair.restore import Haze, restore
from restoration.varnish.colour import delta_e, to_lab
from restoration.varnish.paintings import read_group

RESULTS_PATH = Path("results/haze.json")
PICTURE_PATH = Path("outputs/haze/known_answers.jpg")
VISIBLE = 0.05  # share of haze that counts as part of the patch
SIDE = 512  # pixels on the longest side
REPAIRS = 24  # paintings to repair. Finding haze is quick, so that is tested on all of them


def look_for_haze(models: list, backbone, image: np.ndarray) -> Haze:
    guesses = [guess_haze(model, backbone, image) for model in models]
    return Haze(*(np.mean(side, axis=0) for side in zip(*guesses, strict=True)))


def marked(haze: Haze, level: str) -> np.ndarray:
    """True on the patches the app would suggest."""
    nothing = Marks([], np.zeros(haze.strength.shape, np.int32))
    marks = add_faded(nothing, haze.strength, HAZE_CUTOFFS[level])
    return marks.faded({m.id for m in marks.marks if m.kind == FADED})


def repair_one(job: tuple) -> tuple[dict, dict, np.ndarray]:
    """Colour error and texture for each way to repair one painting, and a row of pictures."""
    cv2.setNumThreads(1)
    painting, seen, cracks, strength, haze, faded = job
    patch = strength > VISIBLE
    lines = cv2.dilate(cracks.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    results = {
        "left_as_it_is": seen,
        "fill_cracks": fill(seen, lines),
        "fill_patch": fill(seen, lines | patch),
        "lift_then_fill": restore(seen, lines, faded, haze).picture,
    }
    real, wanted = to_lab(painting), roughness(painting)[patch].mean()
    error = {n: float(delta_e(to_lab(r)[patch], real[patch]).mean()) for n, r in results.items()}
    texture = {n: float(roughness(r)[patch].mean() / wanted) for n, r in results.items()}
    shown = (*results.values(), painting)
    return error, texture, np.hstack([cv2.resize(p, (280, 280), interpolation=3) for p in shown])


def main() -> None:
    parser = argparse.ArgumentParser(description="Score repairs of faded patches")
    parser.add_argument("--group", choices=("choose", "test"), default="choose")
    group = parser.parse_args().group
    models, backbone = load_models(), load_model()
    found = {level: {"haze_found": [], "false_alarm": []} for level in HAZE_CUTOFFS}
    jobs = []
    for number, painting in read_group(group).items():
        scale = SIDE / max(painting.shape[:2])
        painting = cv2.resize(painting, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        rng = np.random.default_rng([7, number])
        colour, strength = random_colour(rng), random_haze(painting.shape[:2], rng)
        seen, cracks = add_cracks(add_haze(painting, strength, colour), strength > 0.2, rng)
        clear_guess = look_for_haze(models, backbone, painting)
        haze = look_for_haze(models, backbone, seen)
        for level, f in found.items():
            f["false_alarm"].append(float(marked(clear_guess, level).mean()))
            faded = marked(haze, level)  # ends with the last level, thorough
            f["haze_found"].append(float(strength[faded].sum() / strength.sum()))
        jobs.append((painting, seen, cracks, strength, haze, faded))
    # Fresh processes, because PyTorch and OpenCV can hang in copied ones.
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        errors, textures, rows = zip(*pool.map(repair_one, jobs[:REPAIRS]), strict=True)
    error = {n: [e[n] for e in errors] for n in errors[0]}
    summary = {
        "paintings_repaired": len(errors),
        "colour_error": {n: round(float(np.mean(e)), 2) for n, e in error.items()},
        "lift_minus_fill_cracks": _range(error["fill_cracks"], error["lift_then_fill"]),
        "lift_minus_fill_patch": _range(error["fill_patch"], error["lift_then_fill"]),
        "texture_kept": {
            n: round(float(np.median([t[n] for t in textures])), 2) for n in textures[0]
        },
        "paintings_searched": len(jobs),
        "finding": {
            level: {
                "haze_found": round(float(np.mean(f["haze_found"])), 3),
                "clear_paintings_with_a_false_alarm": round(
                    float(np.mean(np.array(f["false_alarm"]) > 0)), 3
                ),
                "clear_paint_called_haze": round(float(np.mean(f["false_alarm"])), 4),
            }
            for level, f in found.items()
        },
    }
    print(json.dumps(summary, indent=2))
    PICTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(PICTURE_PATH), np.vstack(rows[:8])[..., ::-1])
    if group == "test":
        RESULTS_PATH.write_text(json.dumps(summary, indent=2) + "\n")


def _range(before: list[float], after: list[float]) -> list[float]:
    return [round(v, 2) for v in paired_bootstrap(before, after)]


if __name__ == "__main__":
    main()

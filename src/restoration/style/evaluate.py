"""Test the hair rebuild on portraits where the real hair is known.

    python -m restoration.style.evaluate --group test

Lays heavy made-up wear over the hair of well-kept Met portraits, rebuilds it, and compares the
result with the hair that was really there. As in real use, a person describes the hair in a few
words, such as "dark brown, with curls piled up on top". So the colour is partly given, not found.
Settings may be chosen on "choose". "test" is only for the final score.

A rebuild is a guess, so it can't match strand for strand. The scores ask whether it is about the
right colour, keeps the painter's light and dark, and is as textured as the real paint.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from restoration.haze.colour import _noise
from restoration.marking.crops import load_painting
from restoration.repair.evaluate import roughness
from restoration.repair.fill import fill
from restoration.style.rebuild import HAIR, Painter, rebuild
from restoration.varnish.colour import delta_e, to_lab
from restoration.wear.colour import add_wear, random_grey

LIST_PATH = Path("splits/hair_portraits.json")
MASKS_DIR = Path("data/hair")
OUT = Path("outputs/style")
SIDE = 768


def read_portrait(entry: dict) -> tuple[np.ndarray, np.ndarray]:
    """A square around the head, and where its hair is."""
    top, left, side = entry["top"], entry["left"], entry["side"]
    square = load_painting(entry["object_id"]).crop((left, top, left + side, top + side))
    square = square.resize((SIDE, SIDE), Image.Resampling.LANCZOS)
    hair = np.asarray(Image.open(MASKS_DIR / f"{entry['object_id']}.png").convert("L")) > 127
    return np.asarray(square), hair


def wear_hair(image: np.ndarray, hair: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Heavy, uneven grey wear over the hair: 60% to 95% of the paint is hidden."""
    broad = 0.78 + 0.1 * _noise(hair.shape, 60, rng)
    worn = add_wear(image, broad.clip(0.6, 0.95).astype(np.float32), random_grey(rng), rng)
    return np.where(hair[..., None], worn, image)


def score(result: np.ndarray, real: np.ndarray, hair: np.ndarray) -> dict[str, float]:
    new, old = to_lab(result), to_lab(real)
    broad = [cv2.GaussianBlur(lab[..., 0], (0, 0), 6)[hair] for lab in (new, old)]
    mean_new, mean_old = (np.tile(lab[hair].mean(0), (1, 1)) for lab in (new, old))
    return {
        "colour_error": float(delta_e(new[hair], old[hair]).mean()),
        "average_colour_error": float(delta_e(mean_new, mean_old).mean()),
        "light_kept": float(np.corrcoef(*broad)[0, 1]),
        "texture": float(roughness(result)[hair].mean() / roughness(real)[hair].mean()),
    }


def run(group: str, painter: Painter, folder: Path, use_reference: bool = True) -> dict:
    scores = {}
    folder.mkdir(parents=True, exist_ok=True)
    for entry in json.loads(LIST_PATH.read_text())[group]:
        real, hair = read_portrait(entry)
        worn = wear_hair(real, hair, np.random.default_rng([11, entry["object_id"]]))
        rebuilt = rebuild(
            worn,
            hair,
            ~hair,
            HAIR.format(look=entry["look"]),
            painter,
            side=SIDE,
            use_reference=use_reference,
        ).picture
        assert np.array_equal(rebuilt[~hair], worn[~hair])
        results = {"left_as_it_is": worn, "lama": fill(worn, hair), "style": rebuilt}
        for name, result in results.items():
            scores.setdefault(name, []).append(score(result, real, hair))
        row = np.hstack([*results.values(), real])
        Image.fromarray(row).save(folder / f"{entry['object_id']}.png")
        print(entry["object_id"], json.dumps(scores["style"][-1]), flush=True)
    return {
        name: {key: round(float(np.mean([s[key] for s in each])), 2) for key in each[0]}
        for name, each in scores.items()
    } | {"portraits": len(scores["style"])}


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the hair rebuild")
    parser.add_argument("--group", choices=("choose", "test"), default="choose")
    parser.add_argument("--no-reference", action="store_true", help="don't show it clean paint")
    given = parser.parse_args()
    from restoration.style.painter import paint

    name = given.group + ("-no-reference" if given.no_reference else "")
    results = run(given.group, paint, OUT / name, not given.no_reference)
    text = json.dumps(results, indent=2)
    print(text)
    (OUT / f"{name}.json").write_text(text + "\n")


if __name__ == "__main__":
    main()

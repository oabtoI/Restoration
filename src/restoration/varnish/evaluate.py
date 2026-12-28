"""Test the varnish model on paintings by artists it never saw.

    python -m restoration.varnish.evaluate

Each painting is tested untouched, and with light, medium and heavy made-up varnish. The score is
the colour error left compared with the untouched photo (Delta E 2000, lower is better).
"""

import json
from pathlib import Path

import cv2
import numpy as np

from restoration.metrics import paired_bootstrap
from restoration.varnish.colour import (
    add_varnish,
    colour_error,
    random_varnish,
    remove_varnish,
    to_lab,
    to_light,
    to_srgb,
    uneven,
)
from restoration.varnish.model import guess_varnish, load_models
from restoration.varnish.paintings import read_group

RESULTS_PATH = Path("results/varnish.json")
PICTURE_PATH = Path("outputs/varnish/examples.jpg")
AMOUNTS = {"none": 0.0, "light": 0.3, "medium": 0.8, "heavy": 1.5}


def grey_world(image: np.ndarray) -> np.ndarray:
    """The classic correction: assume that a picture's colours average out to grey."""
    light = to_light(image)
    average = light.mean(axis=(0, 1))
    return to_srgb(light * average.max() / np.maximum(average, 1e-4))


def white_patch(image: np.ndarray) -> np.ndarray:
    """Another classic: assume that the brightest part of a picture is white."""
    light = to_light(image)
    brightest = np.percentile(light, 99, axis=(0, 1))
    return to_srgb(light * brightest.max() / np.maximum(brightest, 1e-4))


class UsualColours:
    """Shift each picture so its average colour matches the average training painting."""

    def __init__(self, paintings: list[np.ndarray]) -> None:
        averages = np.array([to_light(p[::4, ::4]).mean(axis=(0, 1)) for p in paintings])
        self.balance = np.median(averages / averages[:, :1], axis=0)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        light = to_light(image)
        average = np.maximum(light.mean(axis=(0, 1)), 1e-4)
        change = self.balance / (average / average[0])
        return to_srgb(light * change / change.min())


def warmth(image: np.ndarray) -> float:
    """How yellow a photo is on average."""
    return float(to_lab(image[::4, ::4])[..., 2].mean())


def shrink(image: np.ndarray, side: int = 256) -> np.ndarray:
    scale = side / max(image.shape[:2])
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def main() -> None:
    models = load_models()
    if not models:
        raise SystemExit("Train the model first: python -m restoration.varnish.model")
    methods = {
        "do_nothing": lambda image: image,
        "grey_world": grey_world,
        "white_patch": white_patch,
        "usual_colours": UsualColours(list(read_group("train").values())),
        "varnish_model": lambda image: remove_varnish(image, guess_varnish(models, image)),
    }
    paintings = {n: shrink(image) for n, image in read_group("test").items()}
    errors = {amount: {name: [] for name in methods} for amount in AMOUNTS}
    guesses = {amount: [] for amount in AMOUNTS}
    for amount, depth in AMOUNTS.items():
        for number, clean in paintings.items():
            rng = np.random.default_rng([7, number])  # the same varnish at every amount
            seen = clean
            if depth:
                varnish = random_varnish(rng, depth)
                seen = add_varnish(clean, varnish, uneven(clean.shape[:2], rng))
            guesses[amount].append(guess_varnish(models, seen).depth)
            for name, method in methods.items():
                errors[amount][name].append(colour_error(method(seen), clean))

    order = np.argsort([warmth(image) for image in paintings.values()])
    third = len(order) // 3
    left_alone = np.array(errors["none"]["varnish_model"])
    results = {
        "paintings": len(paintings),
        "models_averaged": len(models),
        "colour_error": {
            amount: {name: round(float(np.mean(e)), 2) for name, e in by_method.items()}
            for amount, by_method in errors.items()
        },
        # Below 0 means the model leaves less error than the other method.
        "model_minus": {
            other: {
                amount: [
                    round(v, 2)
                    for v in paired_bootstrap(
                        errors[amount][other], errors[amount]["varnish_model"]
                    )
                ]
                for amount in AMOUNTS
            }
            for other in methods
            if other != "varnish_model"
        },
        "share_of_paintings_improved": {
            amount: round(
                float(
                    np.mean(np.less(errors[amount]["varnish_model"], errors[amount]["do_nothing"]))
                ),
                2,
            )
            for amount in AMOUNTS
            if amount != "none"
        },
        "average_depth_guessed": {a: round(float(np.mean(g)), 2) for a, g in guesses.items()},
        "change_to_untouched_paintings": {
            "coolest_third": round(float(left_alone[order[:third]].mean()), 2),
            "warmest_third": round(float(left_alone[order[-third:]].mean()), 2),
            "nine_in_ten_below": round(float(np.percentile(left_alone, 90)), 2),
        },
        "real_depth_vs_guess_correlation": round(
            float(
                np.corrcoef(
                    np.repeat(list(AMOUNTS.values()), len(paintings)),
                    np.concatenate(list(guesses.values())),
                )[0, 1]
            ),
            2,
        ),
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    save_examples(models, paintings)


def save_examples(models, paintings: dict[int, np.ndarray], count: int = 10) -> None:
    """Rows: with made-up varnish, the model's correction, the untouched photo."""
    columns = []
    for number in list(paintings)[:count]:
        clean = paintings[number]
        rng = np.random.default_rng([7, number])
        varnish = random_varnish(rng, AMOUNTS["medium"])
        seen = add_varnish(clean, varnish, uneven(clean.shape[:2], rng))
        fixed = remove_varnish(seen, guess_varnish(models, seen))
        columns.append(np.vstack([cv2.resize(p, (200, 200)) for p in (seen, fixed, clean)]))
    PICTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(PICTURE_PATH), np.hstack(columns)[..., ::-1])


if __name__ == "__main__":
    main()

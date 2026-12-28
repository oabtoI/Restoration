"""Test the repair on damage we made ourselves, where the original paint is known.

    python -m restoration.repair.evaluate

Takes the shapes of real missing paint and cracks from ARTeFACT, cuts them out of well-kept Met
paintings, repairs them, and compares the result with the paint that was really there. Real damage
has no answer to compare with, so this is the closest fair test.
"""

import json
from pathlib import Path

import cv2
import numpy as np

from restoration.detector.healthy import LIST_PATH, read_healthy
from restoration.detector.prepare import read_prepared
from restoration.labels import group_mask
from restoration.metrics import paired_bootstrap
from restoration.repair.fill import fill
from restoration.splits import SPLIT_PATH
from restoration.varnish.colour import delta_e, to_lab

RESULTS_PATH = Path("results/repair.json")
PICTURE_PATH = Path("outputs/repair/known_answers.jpg")
SIDE = 768  # pixels along one side of a test area
DAMAGE = 235  # the colour of the holes, so no hint of the original is left


def damage_shapes(kind: str, paintings: list, rng: np.random.Generator, count: int) -> list:
    """Real outlines of damage that cover between 1% and 30% of a square."""
    shapes = []
    masks = [m for m in (group_mask(p.labels, kind) for p in paintings) if m.any()]
    for _ in range(100 * count):
        mask = masks[rng.integers(len(masks))]
        places = np.argwhere(mask[::8, ::8]) * 8
        top, left = places[rng.integers(len(places))] - SIDE // 2 if len(places) else (0, 0)
        top, left = np.clip((top, left), 0, np.maximum(np.array(mask.shape) - SIDE, 0))
        shape = mask[top : top + SIDE, left : left + SIDE]
        if shape.shape == (SIDE, SIDE) and 0.01 <= shape.mean() <= 0.3:
            shapes.append(cv2.dilate(shape.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
            if len(shapes) == count:
                break
    return shapes


def opencv_fill(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The classic repair, which only smears in the colours at the edge of a hole."""
    return cv2.inpaint(image, mask.astype(np.uint8), 5, cv2.INPAINT_TELEA)


def roughness(image: np.ndarray) -> np.ndarray:
    """How much fine texture there is around each pixel."""
    light = to_lab(image)[..., 0]
    fine = light - cv2.GaussianBlur(light, (0, 0), 2)
    return np.sqrt(cv2.GaussianBlur(fine**2, (0, 0), 6))


def main() -> None:
    rng = np.random.default_rng(0)
    folds = json.loads(SPLIT_PATH.read_text())["folds"]
    damaged = [read_prepared(i) for ids in folds for i in ids]
    healthy = json.loads(LIST_PATH.read_text())["test"][:20]
    methods = {"left_as_it_is": lambda i, m: i, "opencv": opencv_fill, "lama": fill}
    results, rows = {}, []
    for kind in ("missing_paint", "thin_lines"):
        shapes = damage_shapes(kind, damaged, rng, len(healthy))
        error = {name: [] for name in methods}
        texture = {name: [] for name in methods}
        for number, shape in zip(healthy, shapes, strict=True):
            painting = np.asarray(read_healthy(number, False).image)
            top, left = (int(rng.integers(0, side - SIDE + 1)) for side in painting.shape[:2])
            original = painting[top : top + SIDE, left : left + SIDE].copy()
            holed = original.copy()
            holed[shape] = DAMAGE
            repaired = {name: method(holed, shape) for name, method in methods.items()}
            wanted = roughness(original)[shape].mean()
            for name, result in repaired.items():
                assert np.array_equal(result[~shape], original[~shape])
                error[name].append(
                    float(delta_e(to_lab(result)[shape], to_lab(original)[shape]).mean())
                )
                texture[name].append(float(roughness(result)[shape].mean() / wanted))
            if len(rows) < 6 * (1 if kind == "missing_paint" else 2) and len(error["lama"]) <= 6:
                rows.append(np.hstack([holed, repaired["opencv"], repaired["lama"], original]))
        results[kind] = {
            "areas": len(shapes),
            "colour_error": {n: round(float(np.mean(e)), 2) for n, e in error.items()},
            "lama_minus_opencv": [
                round(v, 2) for v in paired_bootstrap(error["opencv"], error["lama"])
            ],
            # 1 means the repair is as textured as the real paint. Below 1 is too smooth.
            "texture_kept": {
                n: round(float(np.median(t)), 2) for n, t in texture.items() if n != "left_as_it_is"
            },
        }
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    PICTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    small = [cv2.resize(r, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for r in rows]
    cv2.imwrite(str(PICTURE_PATH), np.vstack(small)[..., ::-1])


if __name__ == "__main__":
    main()

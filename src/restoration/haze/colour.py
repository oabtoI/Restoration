"""What a white haze does to paint, how to lift it off, and how to make one for practice.

Blanched varnish, bloom and mould scatter light, so paint under them looks paler:

    seen = strength * COLOUR + (1 - strength) * paint

`strength` is 0 for clear paint and 1 where nothing shows through. Where it is below about 0.8, the
real paint can still be recovered from the photo. Above that, there is only a guess.
"""

import cv2
import numpy as np

MOST_CONTRAST = 1.6
BROAD = 0.006  # what counts as fine detail, as a share of the longest side


def add_haze(image: np.ndarray, strength: np.ndarray, colour: np.ndarray) -> np.ndarray:
    strength = strength[..., None]
    return (image * (1 - strength) + colour * strength).clip(0, 255).round().astype(np.uint8)


def lift_haze(
    image: np.ndarray, strength: np.ndarray, colour: np.ndarray, most: float = MOST_CONTRAST
) -> np.ndarray:
    """Undo `add_haze`. Broad colours are corrected fully, and fine detail by at most `most` times.

    Haze also flattens contrast, and undoing that makes grain, cracks and any unevenness in the haze
    itself stand out just as much as the paint.
    """
    strength = strength.clip(0, 0.95)[..., None]
    seen = image.astype(np.float32)
    broad = cv2.GaussianBlur(seen, (0, 0), max(1.0, max(image.shape[:2]) * BROAD))
    stretch = 1 / (1 - strength)
    paint = (broad - strength * colour) * stretch + (seen - broad) * np.minimum(stretch, most)
    paint = np.where(strength > 0, paint, seen)
    return paint.clip(0, 255).round().astype(np.uint8)


def random_colour(rng: np.random.Generator) -> np.ndarray:
    """From warm white to the cool blue-grey of blanching."""
    warm = rng.uniform(-1, 0.6)
    return rng.uniform(185, 250) + np.array([9, 0, -14], np.float32) * np.float32(warm)


def random_haze(shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """One to three soft, uneven patches. Returns the strength at each pixel."""
    height, width = shape
    y, x = np.mgrid[:height, :width].astype(np.float32)
    clear = np.ones(shape, np.float32)
    for _ in range(rng.integers(1, 4)):
        size = rng.uniform(0.07, 0.28) * min(shape)
        away = np.hypot(
            (y - rng.uniform(0, height)) / rng.uniform(0.7, 1.4),
            (x - rng.uniform(0, width)) / rng.uniform(0.7, 1.4),
        )
        ragged = rng.uniform(0.1, 0.4) * _noise(shape, size / 2, rng)
        ragged += rng.uniform(0, 0.1) * _noise(shape, size / 8, rng)
        soft = np.exp(rng.uniform(np.log(0.05), np.log(0.4)))
        patch = 1 / (1 + np.exp(((away / size + ragged - 1) / soft).clip(-30, 30)))
        thickness = rng.uniform(0.25, 0.97)
        mottled = 1 + rng.uniform(0, 0.12) * _noise(shape, rng.uniform(1.5, 6), rng)
        clear *= 1 - (thickness * patch * mottled).clip(0, 0.98)
    strength = 1 - clear
    return np.where(strength < 0.02, 0, strength)


def _noise(shape: tuple[int, int], size: float, rng: np.random.Generator) -> np.ndarray:
    grid = max(2, round(shape[0] / size)), max(2, round(shape[1] / size))
    noise = cv2.resize(
        rng.normal(0, 1, grid).astype(np.float32), shape[::-1], interpolation=cv2.INTER_CUBIC
    )
    return noise / max(1e-6, float(noise.std()))


def add_cracks(image: np.ndarray, where: np.ndarray, rng: np.random.Generator):
    """Dark cracks along the borders between random cells. Returns the picture and the cracks."""
    height, width = where.shape
    cell = np.exp(rng.uniform(np.log(0.012), np.log(0.06))) * min(height, width)
    seeds = np.ones((height, width), np.uint8)
    count = max(3, int(height * width / cell**2))
    seeds[rng.integers(0, height, count), rng.integers(0, width, count)] = 0
    _, cells = cv2.distanceTransformWithLabels(seeds, cv2.DIST_L2, 5)
    edge = cv2.morphologyEx(cells.astype(np.float32), cv2.MORPH_GRADIENT, np.ones((2, 2))) > 0
    cracks = edge & where
    result = image.astype(np.float32)
    result[cracks] *= rng.uniform(0.15, 0.7)
    return result.round().astype(np.uint8), cracks

"""Makes practice wear: the grey, grainy layer that rubbing, grime and lost varnish leave on paint.

White haze (see `restoration.haze`) is pale and smooth. Wear is a middle grey, so it makes skin
darker and dark backgrounds lighter, and it breaks up into grain, canvas threads and pale cracks.

Rubbing can also take the paint right off the raised threads of the canvas. The layer below then
shows in hard-edged streaks and cross-hatching, with sound paint left in between.
"""

import cv2
import numpy as np

from restoration.haze.colour import _noise


def random_grey(rng: np.random.Generator) -> np.ndarray:
    warm = rng.uniform(-1, 1)
    return rng.uniform(85, 165) + np.array([7, 1, -7], np.float32) * np.float32(warm)


def random_wear(shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """One to four ragged areas, some of them most of the picture. Broad strength from 0 to 1."""
    height, width = shape
    y, x = np.mgrid[:height, :width].astype(np.float32)
    clear = np.ones(shape, np.float32)
    for _ in range(rng.integers(1, 5)):
        size = np.exp(rng.uniform(np.log(0.08), np.log(0.55))) * min(shape)
        centre = rng.uniform(0, height), rng.uniform(0, width)
        if rng.random() < 0.3:  # a straight side, as where cleaning stopped
            angle = rng.uniform(0, 2 * np.pi)
            away = 1 + ((y - centre[0]) * np.sin(angle) + (x - centre[1]) * np.cos(angle)) / size
        else:
            away = np.hypot(
                (y - centre[0]) / rng.uniform(0.6, 1.6), (x - centre[1]) / rng.uniform(0.6, 1.6)
            )
            away /= size
        ragged = rng.uniform(0.1, 0.45) * _noise(shape, size / 2, rng)
        ragged += rng.uniform(0, 0.15) * _noise(shape, max(4, size / 8), rng)
        soft = np.exp(rng.uniform(np.log(0.03), np.log(0.3)))
        patch = 1 / (1 + np.exp(((away + ragged - 1) / soft).clip(-30, 30)))
        uneven = 1 + rng.uniform(0.05, 0.35) * _noise(shape, rng.uniform(12, 60), rng)
        clear *= 1 - (rng.uniform(0.25, 0.9) * patch * uneven).clip(0, 0.92)
    strength = 1 - clear
    return np.where(strength < 0.03, 0, strength).astype(np.float32)


def add_wear(
    image: np.ndarray, strength: np.ndarray, grey: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Lay grey over the paint, broken up by grain. `strength` is its broad thickness."""
    shape = strength.shape
    grain = _noise(shape, rng.uniform(1, 2.2), rng)
    if rng.random() < 0.6:
        grain += rng.uniform(0.3, 1.2) * _threads(shape, rng)
    if rng.random() < 0.6:
        grain += rng.uniform(0.5, 1.6) * _pale_cracks(shape, rng)
    grain /= grain.std()
    thick = (strength * (1 + rng.uniform(0.15, 0.6) * grain)).clip(0, 0.97)[..., None]
    layer = grey + (rng.uniform(5, 28) * grain)[..., None]
    return (image * (1 - thick) + layer * thick).clip(0, 255).round().astype(np.uint8)


def rub_through(image: np.ndarray, strength: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Bare the layer under the paint along the canvas threads.

    `strength` is the share of the paint that is gone around each point.
    """
    shape = strength.shape
    wide, long = rng.uniform(0.7, 1.8), rng.uniform(6, 30)
    blobs = _noise(shape, rng.uniform(1.5, 5), rng)
    pattern = rng.uniform(0.1, 0.45) * blobs / blobs.std()
    across, down = rng.uniform(0.2, 1, 2)
    for share, (x, y) in ((across, (long, wide)), (down, (wide, long))):
        streaks = rng.normal(0, 1, shape).astype(np.float32)
        streaks = cv2.GaussianBlur(streaks, (0, 0), sigmaX=x, sigmaY=y)
        pattern += share * streaks / streaks.std()
    # The value that this share of the pattern lies above, for every share from 0 to 1.
    limits = np.quantile(pattern[::3, ::3], np.linspace(1, 0, 101))
    limit = np.interp(strength, np.linspace(0, 1, 101), limits).astype(np.float32)
    bare = (0.5 + (pattern - limit) / rng.uniform(0.2, 0.8)).clip(0, 1) * (strength > 0)
    here = strength > 0.2
    paint = image[here].mean(0) if here.any() else image.mean((0, 1))
    for _ in range(20):  # a layer that looks just like the paint would not show
        below = rng.uniform(35, 205) + np.array([1, 0, -1]) * rng.uniform(-6, 32)
        if abs(below.mean() - paint.mean()) > 22:
            break
    below = below + (rng.uniform(2, 9) * _noise(shape, rng.uniform(0.8, 2.5), rng))[..., None]
    bare = (bare * rng.uniform(0.6, 1))[..., None]
    return (image * (1 - bare) + below * bare).clip(0, 255).round().astype(np.uint8)


def _threads(shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Canvas threads: streaks that run across, down, or both ways."""
    total = np.zeros(shape, np.float32)
    ways = [(1, 15), (15, 1)] if rng.random() < 0.5 else [[(1, 15), (15, 1)][rng.integers(2)]]
    for size in ways:
        total += cv2.blur(rng.normal(0, 1, shape).astype(np.float32), size)
    return total / total.std()


def _pale_cracks(shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """A fine network: the places where smooth noise crosses zero."""
    noise = _noise(shape, rng.uniform(4, 11), rng)
    lines = np.exp(-((noise / rng.uniform(0.1, 0.25)) ** 2)).astype(np.float32)
    return (lines - lines.mean()) / lines.std()

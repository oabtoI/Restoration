"""Narrow a wide band of suspected damage to the thin split or crack inside it.

The damage model marks a band many times wider than a thin split. Repairing the whole band would
wipe out healthy paint beside the split, such as the light in an eye.
"""

import cv2
import numpy as np

from restoration.second_look.strokes import SIDE, at_side

ASIDE = 3  # pixels at the size used by `strokes`: a split differs from paint this far beside it
LENGTH = 111  # a split is at least about this long, and nearly straight over that length
CLEAR, FAINT = 2.6, 1.7  # times as strong as the brushwork nearby. A faint part touches a clear one
STANDS_OUT = 12  # grey levels, compared with the middle grey of a square AROUND pixels wide
AROUND = 31
MOST = 16  # grey levels: one pixel never counts for more
LEAST = 8  # grey levels: anything weaker is not a split
BAND = 28  # only bands up to twice this wide are narrowed, never large areas of lost paint
SMALL_SIDE = (
    SIDE // 2
)  # slanted lines can be wider than a split, and are easier to see at half the size
SPEAR = 151  # pixels at that size: a slanted line is looked for in pieces this long
HALF = 0.5  # of the longest side: a slanted line at least this long is a question for a person
SLANT = 12  # degrees away from straight up or straight across
SURELY = 9  # grey levels: how much it has to differ along its whole length
EDGE = 2  # pixels beside the split that are repaired with it


def narrow(image: np.ndarray, found: np.ndarray) -> np.ndarray:
    """`found` without the plain paint on either side of a long, thin split.

    Whatever stands out beside the split is kept, because it is usually flaking or another crack.
    """
    small = at_side(image)
    size, full = small.shape[1::-1], found.shape[::-1]
    here = cv2.resize(found.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    split = _splits(small, here > 0)
    if not split.any():
        return found
    contrast = apart(small)
    split |= _joined(contrast, here > 0, split)
    beside = cv2.dilate(split.astype(np.uint8), _disc(BAND)) > 0
    wide = cv2.morphologyEx(here, cv2.MORPH_OPEN, _disc(BAND)) > 0
    drop = beside & ~(cv2.dilate(split.astype(np.uint8), _disc(EDGE)) > 0) & ~wide
    drop &= ~(cv2.dilate((np.abs(contrast) > STANDS_OUT).astype(np.uint8), _disc(1)) > 0)
    return found & ~(cv2.resize(drop.astype(np.uint8), full, interpolation=cv2.INTER_NEAREST) > 0)


def slanted(image: np.ndarray, found: np.ndarray) -> np.ndarray:
    """Very long, straight lines that run at a slant, such as a painted spear.

    Wood splits along its grain and canvas along its threads, which is almost always straight up or
    straight across, and cracks at a slant are short or wander. So a person should decide about
    these.
    """
    small = at_side(image, SMALL_SIDE)
    contrast = apart(small).clip(-MOST, MOST)
    angles = np.concatenate(
        [np.arange(SLANT, 90 - SLANT, 1.5), np.arange(90 + SLANT, 180 - SLANT, 1.5)]
    )
    strong = np.max([_ridges(contrast, SPEAR, aside, angles) for aside in (2, 4)], axis=0) > SURELY
    ask = cv2.dilate(strong.astype(np.uint8), _disc(EDGE + 1))
    _, names, stats, _ = cv2.connectedComponentsWithStats(ask)
    long = np.hypot(stats[:, 2], stats[:, 3]) >= HALF * max(ask.shape)
    long[0] = False
    ask = long[names].astype(np.uint8)
    return found & (cv2.resize(ask, found.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0)


def apart(image: np.ndarray) -> np.ndarray:
    """How much lighter or darker each pixel is than the paint around it."""
    grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return grey.astype(np.float32) - cv2.medianBlur(grey, AROUND)


def _splits(image: np.ndarray, found: np.ndarray) -> np.ndarray:
    """True on long lines that are lighter, or darker, than the paint on both sides of them."""
    # With a limit on how much one pixel counts, a line that only crosses a split stays weak.
    best = _ridges(apart(image).clip(-MOST, MOST), LENGTH, ASIDE, np.arange(0, 180, 4))
    usual = np.maximum(cv2.boxFilter(best, -1, (151, 151)), LEAST / CLEAR)
    best[~found] = 0
    _, names = cv2.connectedComponents((best > FAINT * usual).astype(np.uint8))
    clear = np.unique(names[best > CLEAR * usual])
    return np.isin(names, clear[clear > 0])


def _ridges(contrast: np.ndarray, length: int, aside: int, angles: np.ndarray) -> np.ndarray:
    """How much a straight line through each pixel differs from the lines on both sides of it."""
    height, width = contrast.shape
    best = np.zeros(contrast.shape, np.float32)
    middle = length // 2
    for angle in np.deg2rad(angles):
        across, down = middle * np.cos(angle), middle * np.sin(angle)
        line = np.zeros((length, length), np.float32)
        start = (round(middle - across), round(middle - down))
        cv2.line(line, start, (round(middle + across), round(middle + down)), 1)
        along = cv2.filter2D(contrast, -1, line / line.sum())
        sides = [
            cv2.warpAffine(
                along,
                np.float32([[1, 0, -n * np.sin(angle)], [0, 1, n * np.cos(angle)]]),
                (width, height),
                borderMode=cv2.BORDER_REPLICATE,
            )
            for n in (aside, -aside)
        ]
        lighter = along - np.maximum(*sides)
        darker = np.minimum(*sides) - along
        best = np.maximum(best, np.maximum(lighter, darker))
    return best


def _joined(contrast: np.ndarray, found: np.ndarray, split: np.ndarray) -> np.ndarray:
    """Flaked paint and side cracks: whatever stands out like the split does and touches it."""
    joined = np.zeros(split.shape, bool)
    for sign in (1, -1):
        clear = (contrast * sign > STANDS_OUT) & found
        _, names = cv2.connectedComponents(clear.astype(np.uint8))
        joined |= clear & np.isin(names, np.unique(names[split & clear]))
    return joined


def _disc(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)

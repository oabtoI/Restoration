"""Narrow a wide band of suspected damage to the thin split or crack inside it.

The damage model marks a band many times wider than a thin split. Repairing the whole band would
wipe out healthy paint beside the split, such as the light in an eye.
"""

import cv2
import numpy as np

from restoration.second_look.strokes import at_side

ASIDE = 3  # pixels at the size used by `strokes`: a split differs from paint this far beside it
LENGTH = 111  # a split is at least about this long, and nearly straight over that length
CLEAR, FAINT = 2.6, 1.7  # times as strong as the brushwork nearby. A faint part touches a clear one
STANDS_OUT = 12  # grey levels, compared with the middle grey of a square AROUND pixels wide
AROUND = 31
MOST = 16  # grey levels: one pixel never counts for more
LEAST = 8  # grey levels: anything weaker is not a split
BAND = 28  # only bands up to twice this wide are narrowed, never large areas of lost paint
EDGE = 2  # pixels beside the split that are repaired with it


def narrow(image: np.ndarray, found: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`found` without the paint on either side of a long, thin split.

    The second answer is True on what was left out but still stands out. It may be damage too, so
    a person should decide.
    """
    small = at_side(image)
    size, full = small.shape[1::-1], found.shape[::-1]
    here = cv2.resize(found.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    split = _splits(small, here > 0)
    if not split.any():
        return found, np.zeros(found.shape, bool)
    contrast = apart(small)
    split |= _joined(contrast, here > 0, split)
    beside = cv2.dilate(split.astype(np.uint8), _disc(BAND)) > 0
    wide = cv2.morphologyEx(here, cv2.MORPH_OPEN, _disc(BAND)) > 0
    drop = beside & ~(cv2.dilate(split.astype(np.uint8), _disc(EDGE)) > 0) & ~wide
    ask = cv2.dilate((np.abs(contrast) > STANDS_OUT).astype(np.uint8), _disc(1)) > 0
    drop, ask = (
        found & (cv2.resize(m.astype(np.uint8), full, interpolation=cv2.INTER_NEAREST) > 0)
        for m in (drop, drop & ask)
    )
    return found & ~drop, ask


def apart(image: np.ndarray) -> np.ndarray:
    """How much lighter or darker each pixel is than the paint around it."""
    grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return grey.astype(np.float32) - cv2.medianBlur(grey, AROUND)


def _splits(image: np.ndarray, found: np.ndarray) -> np.ndarray:
    """True on long lines that are lighter, or darker, than the paint on both sides of them."""
    # With a limit on how much one pixel counts, a line that only crosses a split stays weak.
    contrast = apart(image).clip(-MOST, MOST)
    height, width = contrast.shape
    best = np.zeros(contrast.shape, np.float32)
    middle = LENGTH // 2
    for angle in np.deg2rad(np.arange(0, 180, 4)):
        across, down = middle * np.cos(angle), middle * np.sin(angle)
        line = np.zeros((LENGTH, LENGTH), np.float32)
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
            for n in (ASIDE, -ASIDE)
        ]
        lighter = along - np.maximum(*sides)
        darker = np.minimum(*sides) - along
        best = np.maximum(best, np.maximum(lighter, darker))
    usual = np.maximum(cv2.boxFilter(best, -1, (151, 151)), LEAST / CLEAR)
    best[~found] = 0
    _, names = cv2.connectedComponents((best > FAINT * usual).astype(np.uint8))
    clear = np.unique(names[best > CLEAR * usual])
    return np.isin(names, clear[clear > 0])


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

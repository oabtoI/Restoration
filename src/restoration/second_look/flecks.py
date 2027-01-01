"""Repair only the small spots in a large area that is still painted.

Brown paint covered in dark spots and bare wood look nearly the same to the damage model, so it can
mark either as missing paint. None of our tries could tell them apart, so the app asks a person.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from restoration.second_look.strokes import at_side

# Pixels are at the size used by `strokes`, and brightness is in grey levels.
AROUND = 61  # a spot differs from the middle grey of a square this wide
STANDS_OUT = 15  # by at least this much
MOST = 60  # one pixel never counts for more when deciding if the spots are dark or light
THICK = 5  # whatever holds a disc of this radius is left alone, as it may be a painted stroke
EDGE = 1  # repaired beside each spot
REACH = 24  # cracks marked this close to the area are treated the same way
LARGE = 0.01  # share of the photo. Smaller areas aren't worth a question
SPOTTED = 0.1  # share of the area. With fewer spots, the answer would change little


@dataclass(frozen=True)
class Spots:
    """Everything small in one photo that is lighter or darker than the paint around it."""

    apart: np.ndarray
    light: np.ndarray
    dark: np.ndarray
    shape: tuple[int, int]  # of the photo

    def inside(self, area: np.ndarray, cracks: np.ndarray | None = None) -> np.ndarray:
        """True on the spots in `area`, and in the marked `cracks` beside it.

        Lost paint shows as spots that are all darker, or all lighter, than the paint around them.
        """
        here = self._small(area)
        strength = self.apart[here].clip(-MOST, MOST).astype(np.float64) ** 3
        found = self.light if strength.sum() > 0 else self.dark
        wanted = area if cracks is None else area | (cracks & self.near(area))
        return self._large(found) & wanted

    def near(self, area: np.ndarray) -> np.ndarray:
        return self._large(cv2.dilate(self._small(area).astype(np.uint8), _disc(REACH)))

    def _small(self, mask: np.ndarray) -> np.ndarray:
        size = self.apart.shape[::-1]
        return cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0

    def _large(self, mask: np.ndarray) -> np.ndarray:
        size = self.shape[::-1]
        return cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0


def find_spots(image: np.ndarray) -> Spots:
    grey = cv2.cvtColor(at_side(image), cv2.COLOR_RGB2GRAY)
    apart = grey.astype(np.int16) - cv2.medianBlur(grey, AROUND)
    light, dark = (_thin(apart * sign > STANDS_OUT) for sign in (1, -1))
    return Spots(apart, light, dark, image.shape[:2])


def worth_asking(spots: Spots, area: np.ndarray) -> bool:
    """Whether repairing only the spots in `area` would be much different from repairing it all."""
    large = area.mean() >= LARGE
    return bool(large and spots.inside(area).sum() >= SPOTTED * area.sum())


def _thin(found: np.ndarray) -> np.ndarray:
    found = found.astype(np.uint8)
    thick = cv2.dilate(cv2.morphologyEx(found, cv2.MORPH_OPEN, _disc(THICK)), _disc(EDGE + 1))
    return cv2.dilate(found & ~thick, _disc(EDGE))


def _disc(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)

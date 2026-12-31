"""Repair everything a person approved: lift white haze first, then fill what is really gone.

The order matters. Filling first would copy the haze's white into every crack. Filling the whole
hazy patch would erase paint that still shows through. So paint is recovered where the haze is thin,
and only damage and thick haze are filled, using nothing but clear paint.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from restoration.haze.colour import lift_haze
from restoration.repair.fill import fill
from restoration.repair.record import How, Repair, recorded

EDGE = 0.1  # haze fainter than this is left alone
SHOWS, HIDDEN = 0.2, 0.4  # lift haze weaker than the first, fill past the second, blend between
RIM = 0.012  # fill this far past thick haze, as a share of the longest side


@dataclass(frozen=True)
class Haze:
    strength: np.ndarray  # height x width, 0 for clear paint and 1 where nothing shows through
    colour: np.ndarray  # red, green and blue, from 0 to 255


def restore(
    image: np.ndarray,
    damage: np.ndarray,
    faded: np.ndarray | None = None,
    haze: Haze | None = None,
    progress=None,
) -> Repair:
    """Only pixels in `damage` or `faded` can change."""
    how = np.where(damage, How.FILLED, How.UNTOUCHED)
    if faded is None or haze is None or not faded.any():
        return recorded(image, fill(image, damage, progress), how)
    # Fade in from the edge, so that the repair has no visible outline.
    strength = np.where(faded, haze.strength * _ramp(haze.strength, EDGE, 2 * EDGE), 0)
    how[faded & ~damage] = How.HAZE_LIFTED
    result = lift_haze(image, strength.astype(np.float32), haze.colour)
    if damage.any():
        result = fill(result, damage, progress)
    # The fast-changing rim of a thick patch can't be lifted cleanly, so it is filled as well.
    side = 2 * max(1, round(RIM * max(image.shape[:2]))) + 1
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))
    thickest = cv2.GaussianBlur(cv2.dilate(strength.astype(np.float32), brush), (0, 0), side / 6)
    guess = np.where(faded, _ramp(thickest, SHOWS, HIDDEN), 0)[..., None]
    how[guess[..., 0] > 0] = How.FILLED
    if guess.any():
        # Learn only from clear paint. Any haze left at the edge of a hole would spread into it.
        unsure = damage | (cv2.dilate(faded.astype(np.uint8), brush) > 0)
        if unsure.all():
            raise ValueError(
                "the haze covers the whole picture, so there is no clear paint to copy"
            )
        result = (result * (1 - guess) + fill(image, unsure, progress) * guess).round()
        result = result.astype(np.uint8)
    return recorded(image, result, how)


def _ramp(value: np.ndarray, low: float, high: float) -> np.ndarray:
    """0 below `low`, 1 above `high`, and a smooth rise between."""
    x = ((value - low) / (high - low)).clip(0, 1)
    return (x * x * (3 - 2 * x)).astype(np.float32)

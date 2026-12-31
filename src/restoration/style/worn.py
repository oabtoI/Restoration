"""Rebuild something under heavy grey or white wear, guided by the paint that still shows.

1. `recover.py` works out the broad colours under the wear. They are too blurry to be hair.
2. The painting model is shown those colours instead of the wear, and paints over them. So the
   parting, the curls and the light fall where the paint underneath has them.
3. `finish.py` calms shine and sharp strokes down to those of good paint in the same photo.

On eight Met portraits with made-up heavy wear over the hair, none of them used for tuning, the
colour came out 8.6 off instead of 21.2, and the shapes followed the real hair better.

A true hole is different: nothing shows there, and the model does better without seeing it
(`holes.py`). What is painted here is still a guess, only a better informed one.
"""

from collections.abc import Callable

import cv2
import numpy as np

from restoration.style.finish import finish
from restoration.style.rebuild import MULTIPLE, Painter, Rebuilt, _resize, window
from restoration.style.recover import Recovered, recover


def rebuild_worn(
    photo: np.ndarray,
    worn: np.ndarray,
    healthy: np.ndarray,
    painter: Painter,
    sentence: str,
    *,
    seed: int = 0,
    side: int = 768,
    look: Callable[[np.ndarray, np.ndarray], Recovered] = recover,
) -> Rebuilt:
    """Repaint where `worn` is True. `sentence` says what is there, such as dark, curly hair.
    The colour has to be in it: without one, the model took pale wear for blond hair.

    `healthy` marks good paint to copy the softness from. `painter` must be one that
    sees what is inside the area, such as `painter.paint`.
    """
    if worn.dtype != bool or worn.shape != photo.shape[:2]:
        raise ValueError("worn must be True or False for every pixel of the photo")
    if not worn.any():
        return Rebuilt(photo.copy(), worn.copy())
    view = window(worn, MULTIPLE)
    small, small_worn = _resize(look(photo, worn).picture[view], worn[view], side)
    painted = painter(small, small_worn, sentence, None, seed)
    height, width = worn[view].shape
    way = cv2.INTER_AREA if width < painted.shape[1] else cv2.INTER_CUBIC
    painted = cv2.resize(painted, (width, height), interpolation=way)
    whole = photo.copy()
    whole[view] = painted
    # No light from the photo, because step 1 has already told the wear from the paint.
    return Rebuilt(finish(whole, photo, worn, healthy & ~worn, light=0), worn.copy())

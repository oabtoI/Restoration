"""Rebuild something under heavy grey or white wear, guided by the paint that still shows.

1. `recover.py` works out the broad colours under the wear. They are too blurry to be hair.
2. The painting model is shown those colours instead of the wear, and paints over them. So the
   parting, the curls and the light fall where the paint underneath has them.

A true hole is different: nothing shows there, and the model does better without seeing it
(`holes.py`). What is painted here is still a guess, only a better informed one.
"""

from collections.abc import Callable

import cv2
import numpy as np

from restoration.style.holes import join
from restoration.style.rebuild import MULTIPLE, Painter, Rebuilt, _resize, window
from restoration.style.recover import Recovered, recover


def rebuild_worn(
    photo: np.ndarray,
    worn: np.ndarray,
    painter: Painter,
    sentence: str,
    *,
    seed: int = 0,
    side: int = 768,
    look: Callable[[np.ndarray, np.ndarray], Recovered] = recover,
) -> Rebuilt:
    """Repaint where `worn` is True. `sentence` says what is there, such as dark, curly hair.

    `painter` must be one that sees what is inside the area, such as `painter.paint`.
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
    result = photo.copy()
    # Only soften the edge. The paint outside is something else, so its colours don't belong here.
    result[view] = join(photo[view], painted, worn[view], own=np.zeros_like(worn[view]))
    return Rebuilt(result, worn.copy())

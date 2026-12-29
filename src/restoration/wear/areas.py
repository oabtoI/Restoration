"""Splits a painting into a few large areas, such as the head, the clothes and the background.

A worn background can then be offered as one choice, apart from a worn face. DINOv2's descriptions
are grouped by how alike they are and how near each other they lie. Nothing here is trained, and the
areas have no names.
"""

import cv2
import numpy as np

AREAS = 4
CLOSENESS = 0.6  # how much being near each other counts
KEPT = 12  # the strongest patterns in DINOv2's description
RIM = 0.04  # share of the photo along the top and the two sides
TOUCHES = 0.2  # an area that fills this share of the rim is probably background


def find_areas(features: np.ndarray, shape: tuple[int, int], count: int = AREAS) -> np.ndarray:
    """A number from 0 to count - 1 for every pixel of a photo that is `shape` high and wide."""
    rows, cols, size = features.shape
    flat = features.reshape(-1, size).astype(np.float64)
    flat = flat - flat.mean(axis=0)
    left, strength, _ = np.linalg.svd(flat, full_matrices=False)
    y, x = np.mgrid[:rows, :cols].reshape(2, -1) / max(rows, cols) * CLOSENESS
    points = np.column_stack([left[:, :KEPT] * strength[:KEPT], y, x]).astype(np.float32)
    cv2.setRNGSeed(0)  # the same photo always gives the same areas
    stop = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 1e-4)
    _, names, _ = cv2.kmeans(points, count, None, stop, 6, cv2.KMEANS_PP_CENTERS)
    names = names.reshape(rows, cols)
    # Smoothing each area's outline also removes stray single patches.
    votes = [
        cv2.resize(
            cv2.GaussianBlur((names == n).astype(np.float32), (0, 0), 1.0),
            shape[::-1],
            interpolation=cv2.INTER_CUBIC,
        )
        for n in range(count)
    ]
    return np.argmax(votes, axis=0).astype(np.int32)


def join_background(areas: np.ndarray) -> tuple[np.ndarray, int | None]:
    """Make the areas behind the subject into one. Returns the areas, and which is the background.

    A background runs along the top and sides of the picture, and a sitter mostly does not. The
    bottom edge is left out, because portraits are cut off there. If every area reaches the rim, as
    in a landscape, there is no telling, so nothing is joined and the answer is None.
    """
    height, width = areas.shape
    edge = max(1, round(RIM * max(height, width)))
    rim = np.zeros(areas.shape, bool)
    rim[:edge] = rim[: round(0.75 * height), :edge] = rim[: round(0.75 * height), -edge:] = True
    share = np.bincount(areas[rim], minlength=areas.max() + 1) / rim.sum()
    behind = [n for n in np.unique(areas) if share[n] >= TOUCHES]
    others = [n for n in np.unique(areas) if share[n] < TOUCHES]
    if not behind or np.isin(areas, others).mean() < 0.1:
        return areas, None
    return np.where(np.isin(areas, behind), behind[0], areas), int(behind[0])

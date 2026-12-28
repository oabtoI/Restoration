"""Fill approved damage from the paint around it.

Uses LaMa, a ready-made model that fills holes in pictures (Apache 2.0). Only pixels inside the
approved mask ever change. The rest of the result is a copy of the photo, byte for byte.
"""

from functools import lru_cache

import cv2
import numpy as np
from huggingface_hub import hf_hub_download

LAMA = {
    "repo_id": "opencv/inpainting_lama",
    "filename": "inpainting_lama_2025jan.onnx",
    "revision": "aee6d22f0a13e5e35af1c9a1c3afd62841fc6f3f",
}
WINDOW, STEP = 512, 384  # LaMa looks at 512 x 512 pixels at a time, and the windows overlap
WIDEST = 40  # pixels from the middle of a hole to its edge before we work on a smaller copy


@lru_cache(maxsize=1)
def _lama() -> cv2.dnn.Net:
    return cv2.dnn.readNetFromONNX(hf_hub_download(**LAMA))


def fill(image: np.ndarray, mask: np.ndarray, progress=None) -> np.ndarray:
    """Repair the pixels where `mask` is True. `progress(done, total)` is called as it goes."""
    if mask.dtype != bool or mask.shape != image.shape[:2]:
        raise ValueError("mask must be True or False for every pixel of the picture")
    if not mask.any():
        return image.copy()
    if mask.all():
        raise ValueError("there is no paint left to learn from")
    work, hole = image, mask
    radius = float(cv2.distanceTransform(np.pad(mask, 1).astype(np.uint8), cv2.DIST_L2, 5).max())
    if radius > WIDEST:
        # LaMa makes mush in the middle of big holes, so sketch those at a smaller size first.
        # Then only a thin band along the edge is filled again at full size, to hide the seam.
        work = _sketch(image, mask, WIDEST / radius)
        middle = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        deep = _holes_wider_than(mask, WIDEST)
        hole = mask & ~(middle & deep)
    filled = _fill_windows(work, hole, progress)
    result = image.copy()
    result[mask] = filled[mask]
    return result


def _holes_wider_than(mask: np.ndarray, radius: float) -> np.ndarray:
    """Only the separate holes that are wider than this somewhere."""
    _, names = cv2.connectedComponents(mask.astype(np.uint8))
    depth = cv2.distanceTransform(np.pad(mask, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    return np.isin(names, np.unique(names[(depth > radius) & mask])) & mask


def _sketch(image: np.ndarray, mask: np.ndarray, scale: float) -> np.ndarray:
    """Fill a smaller copy, enlarge it, and give it the fine grain of the paint nearby."""
    height, width = mask.shape
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    # Average only healthy paint, so damage doesn't bleed into the smaller copy.
    healthy = (~mask).astype(np.float32)
    weight = cv2.resize(healthy, size, interpolation=cv2.INTER_AREA)
    small = cv2.resize(image * healthy[..., None], size, interpolation=cv2.INTER_AREA)
    small = (small / np.maximum(weight, 1e-3)[..., None]).clip(0, 255).astype(np.uint8)
    drawn = _fill_windows(small, weight < 0.5)
    large = cv2.resize(drawn, (width, height), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    blurred = cv2.GaussianBlur(image, (0, 0), 0.5 / scale).astype(np.float32)
    grain = (image.astype(np.float32) - blurred).mean(axis=2)
    near = cv2.dilate(mask.astype(np.uint8), np.ones((41, 41), np.uint8)).astype(bool) & ~mask
    # Skip the damage's own outline, which would look like very rough grain.
    near &= ~cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    spread = 1.4826 * np.median(np.abs(grain[near])) if near.any() else 0.0
    noise = cv2.GaussianBlur(
        np.random.default_rng(0).normal(0, 1, mask.shape).astype(np.float32), (0, 0), 0.8
    )
    large += (noise * spread / noise.std())[..., None]
    result = image.copy()
    result[mask] = large[mask].clip(0, 255).round().astype(np.uint8)
    return result


def _starts(length: int) -> list[int]:
    if length <= WINDOW:
        return [0]
    return [*range(0, length - WINDOW, STEP), length - WINDOW]


def _fill_windows(image: np.ndarray, mask: np.ndarray, progress=None) -> np.ndarray:
    """Run LaMa on every window that has a hole in it, and blend where windows overlap."""
    height, width = mask.shape
    below, right = max(0, WINDOW - height), max(0, WINDOW - width)
    if below or right:
        image = cv2.copyMakeBorder(image, 0, below, 0, right, cv2.BORDER_REFLECT)
        mask = np.pad(mask, ((0, below), (0, right)), mode="symmetric")
    corners = [
        (top, left)
        for top in _starts(mask.shape[0])
        for left in _starts(mask.shape[1])
        if mask[top : top + WINDOW, left : left + WINDOW].any()
    ]
    ramp = np.minimum(np.arange(1, WINDOW + 1), np.arange(WINDOW, 0, -1)).clip(max=64) / 64
    trust = np.outer(ramp, ramp).astype(np.float32)[..., None]
    total = np.zeros((*mask.shape, 3), np.float32)
    weight = np.zeros((*mask.shape, 1), np.float32)
    net = _lama()
    for done, (top, left) in enumerate(corners, start=1):
        window = np.s_[top : top + WINDOW, left : left + WINDOW]
        net.setInput(cv2.dnn.blobFromImage(image[window], 1 / 255), "image")
        net.setInput(mask[window].astype(np.float32)[None, None], "mask")
        total[window] += net.forward()[0].transpose(1, 2, 0) * trust
        weight[window] += trust
        if progress:
            progress(done, len(corners))
    result = image.copy()
    result[mask] = (total[mask] / weight[mask]).clip(0, 255).round().astype(np.uint8)
    return result[:height, :width]

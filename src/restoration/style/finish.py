"""Make repainted paint sit in the painting: its light and dark, its softness and its canvas grain.

The painting model likes glossy, sharp, photo-like results. These steps pull them back towards what
the rest of the picture looks like, using only numbers measured in its healthy paint.
"""

import cv2
import numpy as np

from restoration.varnish.colour import to_lab

BANDS = (1, 2, 4, 8, 16)  # detail sizes in pixels, from canvas grain up to brushstrokes
EDGE = 0.8  # how far, in pixels, the outline of the repaint is softened


def finish(
    painted: np.ndarray,
    photo: np.ndarray,
    mask: np.ndarray,
    healthy: np.ndarray,
    light: float = 0.5,
) -> np.ndarray:
    """Blend the repaint into the photo. Pixels outside `mask` are copied from it exactly.

    `healthy` marks good paint to copy the softness and grain from. `light` says how strongly to
    keep the broad light and dark that still shows through the damage, from 0 to 1.
    """
    if not mask.any():
        return photo.copy()
    lab, old = to_lab(painted), to_lab(photo)
    lab[..., 0] = keep_light(lab[..., 0], old[..., 0], mask, light)
    for channel in range(3):  # colour too, or streaks of gold still look glossy
        lab[..., channel] = match_detail(
            lab[..., channel], old[..., channel], mask, healthy, grain=channel == 0
        )
    lab[..., 0] = lab[..., 0].clip(0, 100)
    repaint = _from_lab(lab)
    result = photo.astype(np.float32)
    result[mask] = repaint[mask]
    # Soften the outline with the good paint beside it. Fading into the photo itself would let a
    # thin line of the old damage show.
    rim = mask & ~cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    result[rim] = cv2.GaussianBlur(result, (0, 0), EDGE)[rim]
    result = result.clip(0, 255).round().astype(np.uint8)
    result[~mask] = photo[~mask]
    return result


def keep_light(new: np.ndarray, old: np.ndarray, mask: np.ndarray, amount: float) -> np.ndarray:
    """Give the repaint the pattern of broad light and dark that is left in the damaged paint.

    Wear makes dark paint paler and flatter, so its overall brightness can't be trusted. Only the
    pattern is used: where the damaged paint is lighter or darker than its own average.
    """
    size = 0.06 * np.sqrt(mask.sum())
    broad_new, broad_old = (_blur_inside(x, mask, size) for x in (new, old))
    wanted = broad_old - broad_old[mask].mean()
    wanted *= broad_new[mask].std() / max(broad_old[mask].std(), 1e-3)
    wanted += broad_new[mask].mean()
    return np.where(mask, new + amount * (wanted - broad_new), new)


def match_detail(
    new: np.ndarray, old: np.ndarray, mask: np.ndarray, healthy: np.ndarray, grain: bool = True
) -> np.ndarray:
    """Calm any detail that is stronger than in healthy paint, and add missing canvas grain."""
    if healthy.sum() < 500:
        return new
    rest, result = new.astype(np.float32), np.zeros_like(new, dtype=np.float32)
    rest_old = old.astype(np.float32)
    for size in BANDS:
        smooth, smooth_old = (_blur_inside(x, m, size) for x, m in ((rest, mask), (rest_old, None)))
        band = rest - smooth
        # Not the average: a few sharp outlines would hide how calm most of the paint is.
        wanted = np.percentile(np.abs((rest_old - smooth_old)[healthy]), 80)
        strength = np.percentile(np.abs(band[mask]), 80)
        band *= min(1.0, wanted / max(strength, 1e-6))
        # Glossy highlights are rare but very strong, so also bend those down to the painting's own.
        most = max(np.percentile(np.abs((rest_old - smooth_old)[healthy]), 98), 1e-3)
        result += most * np.tanh(band / most)
        if grain and size == BANDS[0] and strength < wanted:
            result += _grain(new.shape) * np.sqrt(wanted**2 - strength**2) / 1.28
        rest, rest_old = smooth, smooth_old
    return np.where(mask, result + rest, new)


def _blur_inside(x: np.ndarray, mask: np.ndarray | None, size: float) -> np.ndarray:
    """Blur without letting in anything from outside the mask."""
    x = x.astype(np.float32)
    if mask is None:
        return cv2.GaussianBlur(x, (0, 0), size)
    inside = mask.astype(np.float32)
    weight = cv2.GaussianBlur(inside, (0, 0), size)
    return cv2.GaussianBlur(x * inside, (0, 0), size) / np.maximum(weight, 1e-4)


def _grain(shape: tuple[int, int]) -> np.ndarray:
    noise = np.random.default_rng(0).normal(0, 1, shape).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (0, 0), 0.7)
    return noise / noise.std()


def _from_lab(lab: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2RGB)
    return (rgb * 255).clip(0, 255)

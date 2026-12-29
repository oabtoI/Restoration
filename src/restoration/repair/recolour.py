"""Repair worn paint without redrawing it: keep the painter's light and dark, replace the grey.

Wear hides colour and roughens the surface, but the shading often survives. So for each worn spot:

- **Shadows stay.** Nothing is made lighter on purpose. Where grey made dark paint pale, the broad
  brightness comes down to that of similar clean paint, and its pattern of light and dark stays.
- **The grey becomes paint colour.** The colour comes from clean parts of this same painting that
  show the same kind of thing at the same brightness. DINOv2 judges what is alike.
- **Broken texture is calmed** to the graininess of that clean paint, and no further.

All three grow with the wear, so thin wear is only lifted and thick wear is recoloured. Lines and
brushstrokes that have worn away do not come back.
"""

import cv2
import numpy as np

CELLS = 48  # the painting is compared with itself on a grid this fine along its longest side
CLEAR = 0.08  # wear below this counts as clean paint
FULL = 0.45  # wear above this gets the whole repair
BROAD = 0.012  # what counts as broad light and dark, as a share of the longest side
ALIKE, NEAR, SAME_LIGHT = 0.07, 0.35, 9.0  # how fast a clean spot loses its say
DETAIL = 0.0022  # grain is finer than this share of the longest side


def recolour(
    image: np.ndarray,
    where: np.ndarray,
    wear: np.ndarray,
    features: np.ndarray,
    avoid: np.ndarray | None = None,
    amount: float = 1.0,
) -> np.ndarray:
    """Repair the pixels where `where` is True.

    `wear` is how worn each pixel is, `features` is rows x columns x numbers from DINOv2, and
    nothing is learned from the pixels in `avoid`.
    """
    if not where.any() or amount <= 0:
        return image.copy()
    lab = cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    longest = max(image.shape[:2])
    broad = cv2.GaussianBlur(lab, (0, 0), max(1.0, longest * BROAD))
    grain = lab[..., 0] - cv2.GaussianBlur(lab[..., 0], (0, 0), max(0.8, longest * DETAIL))
    clean = wear < CLEAR
    if avoid is not None:
        clean &= ~avoid
    light, colour, rough = _borrow(broad, np.abs(grain), clean, wear, features)

    # Fade in with the wear, and at the edge of the approved area so that it leaves no outline.
    share = _ramp(wear, CLEAR / 2, FULL) * amount
    inside = cv2.distanceTransform(where.astype(np.uint8), cv2.DIST_L2, 5)
    share = share * np.clip(inside / max(2.0, longest * 0.006), 0, 1)

    result = lab.copy()
    calm = _calm(lab[..., 0], where, grain, rough)
    result[..., 0] += (calm - lab[..., 0]) * np.minimum(1, share * 1.3)
    too_pale = np.maximum(0, broad[..., 0] - light)
    result[..., 0] -= too_pale * share * 0.85
    # Only add colour where the paint has less than it should. Lips and jewels are left alone.
    has, wanted = (np.hypot(c[..., 0], c[..., 1]) for c in (broad[..., 1:], colour))
    turned = np.hypot(*np.moveaxis(broad[..., 1:] - colour, -1, 0))
    dull = np.clip((wanted - has) / 6, 0, 1)
    neutral = np.clip((8 - wanted) / 4, 0, 1) * np.clip((9 - has) / 4, 0, 1)
    tint = np.maximum(dull, neutral) * np.clip(turned / 2, 0, 1) * share * 0.9
    result[..., 1:] += (colour - broad[..., 1:]) * tint[..., None]
    rgb = cv2.cvtColor(result.astype(np.float32), cv2.COLOR_LAB2RGB)
    rgb = (rgb * 255).clip(0, 255).round().astype(np.uint8)
    repaired = image.copy()
    repaired[where] = rgb[where]
    return repaired


def _borrow(broad, grain, clean, wear, features):
    """Brightness, colour and graininess that similar clean paint has, for every pixel."""
    height, width = clean.shape
    scale = CELLS / max(height, width)
    size = max(2, round(width * scale)), max(2, round(height * scale))
    small = lambda x: cv2.resize(x.astype(np.float32), size, interpolation=cv2.INTER_AREA)  # noqa: E731
    share = small(clean)
    mean = small(broad * clean[..., None]) / np.maximum(share, 1e-3)[..., None]
    rough = small(grain * clean) / np.maximum(share, 1e-3)
    now = small(broad)
    alike = np.stack(
        [cv2.resize(f, size) for f in np.moveaxis(features.astype(np.float32), -1, 0)], axis=-1
    ).reshape(size[0] * size[1], -1)
    alike /= np.linalg.norm(alike, axis=1, keepdims=True) + 1e-6
    good = np.flatnonzero(share.ravel() > 0.6)
    if len(good) < 8:
        raise ValueError(
            "almost all of the paint is worn, so there is no clean paint to learn from"
        )
    y, x = np.mgrid[: size[1], : size[0]].reshape(2, -1) / CELLS
    apart = (y[:, None] - y[good]) ** 2 + (x[:, None] - x[good]) ** 2
    match = (alike @ alike[good].T) / ALIKE - apart / NEAR**2 / 2
    match -= match.max(axis=1, keepdims=True)
    level = now[..., 0].ravel()
    their = mean[..., 0].ravel()[good]
    weight = np.exp(match)
    light = weight @ their / weight.sum(1)
    texture = weight @ rough.ravel()[good] / weight.sum(1)
    # Colour depends on brightness too, so a shadow gets the colour of a shadow.
    lit = np.minimum(level, light)
    closer = match - (lit[:, None] - their) ** 2 / SAME_LIGHT**2 / 2
    weight = np.exp(closer - closer.max(axis=1, keepdims=True))
    colour = weight @ mean[..., 1:].reshape(-1, 2)[good] / weight.sum(1)[:, None]
    # Keep some of the hue that is still there, unless there is nothing but grey.
    grid = lambda v: v.reshape(size[1], size[0], -1).squeeze().astype(np.float32)  # noqa: E731
    large = lambda v: cv2.resize(  # noqa: E731
        cv2.GaussianBlur(grid(v), (0, 0), 0.8), (width, height), interpolation=cv2.INTER_CUBIC
    )
    return large(light), large(colour), large(texture)


def _calm(light: np.ndarray, where: np.ndarray, grain: np.ndarray, wanted: np.ndarray):
    """Shrink fine grain to the wanted level, but keep edges such as eyelids and lips."""
    rows, cols = (np.flatnonzero(where.any(axis=a)) for a in (1, 0))
    box = np.s_[max(0, rows[0] - 12) : rows[-1] + 13, max(0, cols[0] - 12) : cols[-1] + 13]
    part = light[box]
    typical = float(np.median(np.abs(grain[where]))) * 1.48
    bytes_ = (part * 2.55).clip(0, 255).astype(np.uint8)
    h = float(np.clip(typical * 2.55 * 1.3, 3, 40))
    smooth = cv2.fastNlMeansDenoising(bytes_, None, h, 5, 15).astype(np.float32) / 2.55
    rest = part - smooth
    here = cv2.GaussianBlur(np.abs(rest), (0, 0), 8)
    keep = np.clip(wanted[box] / np.maximum(here, 1e-3), 0, 1)
    calm = light.copy()
    calm[box] = smooth + rest * keep
    return calm


def _ramp(value: np.ndarray, low: float, high: float) -> np.ndarray:
    x = ((value - low) / (high - low)).clip(0, 1)
    return x * x * (3 - 2 * x)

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

from dataclasses import dataclass

import cv2
import numpy as np

from restoration.repair.record import How, Repair, recorded

CELLS = 48  # the painting is compared with itself on a grid this fine along its longest side
CLEAR = 0.08  # wear below this counts as clean paint
USABLE = 0.22  # paint more worn than this is never borrowed from, and thin wear counts for less
FULL = 0.45  # wear above this gets the whole repair
BROAD = 0.012  # what counts as broad light and dark, as a share of the longest side
ALIKE, NEAR, SAME_LIGHT = 0.04, 0.35, 9.0  # how fast a clean spot loses its say
UNLIKE, SURE = 0.35, 0.65  # below the first, nothing clean is similar enough to borrow from
OPPOSITE = 2.0, 4.0  # colour of the opposite kind this strong starts to count, and counts fully
AROUND, FLECKS = 0.03, 0.1  # how far away it counts, and the share of the paint that is enough
DETAIL = 0.0022  # grain is finer than this share of the longest side
LOOSE = 1.4  # blotches may stay this many times stronger than in clean paint


@dataclass(frozen=True)
class Match:
    """A painting beside its own clean paint. All are maps of the whole picture."""

    lab: np.ndarray
    broad: np.ndarray  # `lab` without its detail
    blotches: np.ndarray  # detail in the brightness that is coarser than grain
    clean: np.ndarray  # 1 for clean paint, falling to 0 with the wear
    light: np.ndarray  # brightness of similar clean paint
    colour: np.ndarray  # its colour, at the brightness of this spot
    rough: np.ndarray  # how strong its grain and its blotches are
    trust: np.ndarray  # from 0 to 1, whether any clean paint is similar enough


def compare(
    image: np.ndarray, wear: np.ndarray, features: np.ndarray, avoid: np.ndarray | None = None
) -> Match:
    """Find what similar clean paint in the same painting looks like, for every pixel."""
    lab = cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    longest = max(image.shape[:2])
    broad = cv2.GaussianBlur(lab, (0, 0), max(1.0, longest * BROAD))
    middle = cv2.GaussianBlur(lab[..., 0], (0, 0), max(0.8, longest * DETAIL))
    grain, blotches = lab[..., 0] - middle, middle - broad[..., 0]
    clean = np.exp(-wear / CLEAR) * (wear < USABLE)
    if avoid is not None:
        clean = clean * ~avoid
    surface = np.abs(np.dstack([grain, blotches]))
    light, colour, rough, trust = _borrow(broad, surface, clean, features)
    return Match(lab, broad, blotches, clean, light, colour, rough, trust)


def recolour(
    image: np.ndarray,
    where: np.ndarray,
    wear: np.ndarray,
    features: np.ndarray,
    avoid: np.ndarray | None = None,
    amount: float = 1.0,
) -> Repair:
    """Repair the pixels where `where` is True.

    `wear` is how worn each pixel is, `features` is rows x columns x numbers from DINOv2, and
    nothing is learned from the pixels in `avoid`. An `amount` below 1 repairs less. Above 1, the
    paint is treated as that many times more worn than it looked.
    """
    if not where.any() or amount <= 0:
        return recorded(image, image, np.zeros(where.shape, np.uint8))
    match = compare(image, wear, features, avoid)
    lab, broad, light, colour, trust = (
        match.lab,
        match.broad,
        match.light,
        match.colour,
        match.trust,
    )
    longest = max(image.shape[:2])
    rough, blotches = match.rough, match.blotches

    # Fade in with the wear, and at the edge of the approved area so that it leaves no outline.
    share = _ramp(wear * max(1, amount), CLEAR / 2, FULL) * min(1, amount)
    inside = cv2.distanceTransform(where.astype(np.uint8), cv2.DIST_L2, 5)
    share = share * np.clip(inside / max(2.0, longest * 0.006), 0, 1)

    result = lab.copy()
    calm = _calm(lab[..., 0], rough[..., 0], max(0.8, longest * DETAIL))
    # Blotches fade where the wear is thick. Thin wear keeps them, since they may be brushwork.
    here = cv2.GaussianBlur(np.abs(blotches), (0, 0), max(2.0, longest * BROAD * 1.5))
    excess = 1 - np.clip(LOOSE * rough[..., 1] / np.maximum(here, 1e-3), 0.25, 1)
    calm = calm - blotches * excess * share
    result[..., 0] += (calm - lab[..., 0]) * np.minimum(1, share * 1.3)
    share = share * trust
    too_pale = np.maximum(0, broad[..., 0] - light)
    result[..., 0] -= too_pale * share * 0.85
    borrowed = share * (too_pale > 0) > 0.01  # a guess, even where a clash below stops the colour
    # Only add colour where the paint has less than it should. Lips and jewels are left alone.
    has, wanted = (np.hypot(c[..., 0], c[..., 1]) for c in (broad[..., 1:], colour))
    turned = np.hypot(*np.moveaxis(broad[..., 1:] - colour, -1, 0))
    dull = np.clip((wanted - has) / 6, 0, 1)
    neutral = np.clip((8 - wanted) / 4, 0, 1) * np.clip((9 - has) / 4, 0, 1)
    # Grey can't turn brown paint blue. If colour of the opposite kind still shows, here or in a
    # few flecks nearby, the clean paint was the wrong match, so none of its colour is used.
    left = cv2.GaussianBlur(lab[..., 1:], (0, 0), max(0.8, longest * DETAIL))
    against = -(left * colour).sum(axis=2) / np.maximum(wanted, 1e-3)
    clash = _ramp(against, *OPPOSITE)
    nearby = cv2.GaussianBlur(clash, (0, 0), longest * AROUND) / FLECKS
    share = share * (1 - np.maximum(clash, nearby.clip(0, 1)))
    tint = np.maximum(dull, neutral) * np.clip(turned / 2, 0, 1) * share * 0.9
    result[..., 1:] += (colour - broad[..., 1:]) * tint[..., None]
    rgb = cv2.cvtColor(result.astype(np.float32), cv2.COLOR_LAB2RGB)
    rgb = (rgb * 255).clip(0, 255).round().astype(np.uint8)
    borrowed |= share * (tint > 0) > 0.01
    how = np.where(borrowed, How.WORN_RECOLOURED, How.WORN_CALMED)
    return recorded(image, rgb, np.where(where, how, How.UNTOUCHED))


def _borrow(broad, surface, clean, features):
    """Brightness, colour and roughness of similar clean paint, and how alike it is, per pixel."""
    height, width = clean.shape
    scale = CELLS / max(height, width)
    size = max(2, round(width * scale)), max(2, round(height * scale))
    small = lambda x: cv2.resize(x.astype(np.float32), size, interpolation=cv2.INTER_AREA)  # noqa: E731
    share = small(clean)
    mean = small(broad * clean[..., None]) / np.maximum(share, 1e-3)[..., None]
    rough = small(surface * clean[..., None]) / np.maximum(share, 1e-3)[..., None]
    now = small(broad)
    alike = np.stack(
        [cv2.resize(f, size) for f in np.moveaxis(features.astype(np.float32), -1, 0)], axis=-1
    ).reshape(size[0] * size[1], -1)
    alike /= np.linalg.norm(alike, axis=1, keepdims=True) + 1e-6
    good = np.flatnonzero(share.ravel() > 0.1)
    if len(good) < 8:
        raise ValueError(
            "almost all of the paint is worn, so there is no clean paint to learn from"
        )
    y, x = np.mgrid[: size[1], : size[0]].reshape(2, -1) / CELLS
    apart = (y[:, None] - y[good]) ** 2 + (x[:, None] - x[good]) ** 2
    likeness = alike @ alike[good].T
    trust = _ramp(likeness.max(axis=1), UNLIKE, SURE)
    match = likeness / ALIKE - apart / NEAR**2 / 2 + np.log(share.ravel()[good])
    match -= match.max(axis=1, keepdims=True)
    level = now[..., 0].ravel()
    their = mean[..., 0].ravel()[good]
    weight = np.exp(match)
    light = weight @ their / weight.sum(1)
    texture = weight @ rough.reshape(-1, 2)[good] / weight.sum(1)[:, None]
    # Colour depends on brightness too, so a shadow gets the colour of a shadow.
    lit = np.minimum(level, light)
    closer = match - (lit[:, None] - their) ** 2 / SAME_LIGHT**2 / 2
    tones = mean[..., 1:].reshape(-1, 2)[good]
    weight = np.exp(closer - closer.max(axis=1, keepdims=True))
    colour = weight @ tones / weight.sum(1)[:, None]
    grid = lambda v: v.reshape(size[1], size[0], -1).squeeze().astype(np.float32)  # noqa: E731
    large = lambda v: cv2.resize(  # noqa: E731
        cv2.GaussianBlur(grid(v), (0, 0), 0.8), (width, height), interpolation=cv2.INTER_CUBIC
    )
    return large(light), large(colour), large(texture), large(trust).clip(0, 1)


def _calm(light: np.ndarray, wanted: np.ndarray, size: float) -> np.ndarray:
    """Shrink fine grain to the wanted level, but keep edges such as eyelids and lips.

    An edge stands out from the usual grain around it, so detail is kept as far as it stands out.
    """
    window = 2 * max(2, round(1.3 * size)) + 1
    mean = cv2.blur(light, (window, window))
    spread = np.maximum(cv2.blur(light * light, (window, window)) - mean * mean, 1e-4)
    # The middle value of a wide neighbourhood is the usual grain, even with a few edges in it.
    height, width = light.shape
    step = max(1, round(2 * size))
    small = cv2.resize(np.sqrt(spread), (max(1, width // step), max(1, height // step)), 0, 0, 0, 3)
    usual = cv2.medianBlur((small * 5).clip(0, 255).astype(np.uint8), 13).astype(np.float32) / 5
    usual = cv2.resize(usual, (width, height), interpolation=cv2.INTER_LINEAR)
    allowed = np.minimum(1, wanted * 1.4 / np.maximum(usual, 1e-3))  # 1.4: mean size to spread
    edge = np.clip((spread - (1.6 * usual) ** 2) / spread, 0, 1)
    return mean + (light - mean) * np.maximum(edge, allowed)


def _ramp(value: np.ndarray, low: float, high: float) -> np.ndarray:
    x = ((value - low) / (high - low)).clip(0, 1)
    return x * x * (3 - 2 * x)

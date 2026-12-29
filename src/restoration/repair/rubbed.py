"""Repair worn paint: fill the bare threads first, then recolour what is grey.

Where rubbing took the paint off the raised threads of the canvas, two things lie side by side:
paint that survived, and the layer below it. Recolouring both would blur them together. So the bare
spots are found first, and filled from the paint left between them. A face crossed by bare threads
keeps its own features that way.

A pale arm on a dark coat is two tones side by side as well. Only spots that run in streaks across
and down, as canvas threads do, are taken to be bare.
"""

import cv2
import numpy as np

from restoration.repair.fill import fill
from restoration.repair.recolour import Match, compare, recolour
from restoration.repair.record import How, Repair, recorded

NEARBY = 0.012  # how far around a spot its two tones are looked for, as a share of the longest side
APART = 9.0  # the two tones differ at least this much in colour
DISTINCT = 3.2  # and by this many times the spread within each tone
ROUGHER = 4.0  # and by this many times the roughness of similar clean paint
TRUSTED = 0.3  # without clean paint at least this similar, there is no telling paint from bare
SMALLEST = 5e-4  # share of the picture. Less than this is not a pattern
WOVEN = 1.25  # bare threads run across and down at least this many times more than on a slant
WOVEN_HERE = 1.1  # the same, around one spot
COMMON = 0.1  # a tone that this share of the clean paint has too can't be told from paint


def repair_worn(
    image: np.ndarray,
    where: np.ndarray,
    wear: np.ndarray,
    features: np.ndarray,
    avoid: np.ndarray | None = None,
    amount: float = 1.0,
) -> Repair:
    """Repair the pixels where `where` is True. See `recolour` for the rest."""
    if not where.any() or amount <= 0:
        return recolour(image, where, wear, features, avoid, amount)
    bare = find_bare(image, where, wear, features, avoid)
    if not bare.any():
        return recolour(image, where, wear, features, avoid, amount)
    # The damage is not to be copied into the bare spots, so it is filled too, and then put back.
    hole = bare if avoid is None else bare | avoid
    share = min(1, amount)
    filled = image * (1 - share) + fill(image, hole) * share
    filled = np.where(bare[..., None], filled.round(), image).astype(np.uint8)
    first = recorded(image, filled, np.where(bare, How.FILLED, How.UNTOUCHED))
    return first.then(recolour(first.picture, where, wear, features, avoid, amount))


def find_bare(
    image: np.ndarray,
    where: np.ndarray,
    wear: np.ndarray,
    features: np.ndarray,
    avoid: np.ndarray | None = None,
) -> np.ndarray:
    """True where the paint is gone and the layer below shows, inside `where`."""
    match = compare(image, wear, features, avoid)
    longest = max(image.shape[:2])
    paint = np.dstack([match.light, match.colour])
    upper, (high, low) = _two_tones(match.lab, max(2.0, longest * NEARBY))
    gap = np.linalg.norm(high - low, axis=2)
    spread = np.minimum(_apart(match.lab, high), _apart(match.lab, low))
    spread = np.sqrt(_blur(spread**2, max(2.0, longest * NEARBY)))
    clear = (gap > APART) & (gap > DISTINCT * spread)
    clear &= gap > ROUGHER * match.rough.sum(axis=2)
    # The tone that looks more like similar clean paint is the paint. Neighbours decide together.
    closer = _blur(_apart(high, paint) - _apart(low, paint), max(2.0, longest * NEARBY) * 2)
    allowed = where & (match.trust > TRUSTED)
    if avoid is not None:
        allowed &= ~avoid
    bare = allowed & clear & (upper != (closer < 0))
    if bare.mean() < SMALLEST:
        return np.zeros_like(bare)
    bare |= _same_layer(match, paint, bare) & allowed
    woven = _woven(bare)
    if np.median(woven[bare]) < WOVEN:
        return np.zeros_like(bare)
    bare &= woven > WOVEN_HERE
    return cv2.dilate(bare.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & allowed


def _two_tones(lab: np.ndarray, size: float) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Sort the pixels around every spot into two tones. Returns which one each has, and both."""
    upper = lab[..., 0] > _blur(lab[..., 0], size)
    for _ in range(3):
        tones = []
        for side in (upper, ~upper):
            weight = side.astype(np.float32)
            total = _blur(lab * weight[..., None], size)
            tones.append(total / (_blur(weight, size) + 1e-3)[..., None])
        upper = _apart(lab, tones[0]) < _apart(lab, tones[1])
    return upper, (tones[0], tones[1])


def _same_layer(match: Match, paint: np.ndarray, bare: np.ndarray) -> np.ndarray:
    """Other spots with the colour of the layer that was found bare, such as wider bald patches."""
    core = cv2.erode(bare.astype(np.uint8), np.ones((2, 2), np.uint8)).astype(bool)
    core = core if core.sum() > 50 else bare
    usual = match.lab[core].mean(axis=0)
    # The layer may change across the picture, so what was found nearby counts most.
    size, weight = max(bare.shape) * 0.06, core.astype(np.float32)
    layer = _blur(match.lab * weight[..., None], size) + usual * 2e-3
    layer /= (_blur(weight, size) + 2e-3)[..., None]
    off = _apart(match.lab, layer)
    limit = np.clip(1.5 * np.median(off[core]), 4, 9)
    clean = match.lab[::4, ::4][match.clean[::4, ::4] > 0.5]
    if len(clean) and (np.linalg.norm(clean - usual, axis=1) < limit).mean() > COMMON:
        return np.zeros_like(bare)
    return (off < limit) & (_apart(match.lab, paint) > off + 6)


def _woven(bare: np.ndarray) -> np.ndarray:
    """How much more the pattern runs across or down than on a slant, around every pixel."""
    longest = max(bare.shape)
    pattern = bare.astype(np.float32)
    pattern -= _blur(pattern, max(2.0, longest * NEARBY))
    length = max(9, round(longest * NEARBY)) | 1
    middle, slant = length // 2, round(length / 2.83)  # the same length on a slant
    lines = np.zeros((4, length, length), np.float32)
    lines[0, middle], lines[1, :, middle] = 1, 1
    steps = np.arange(-slant, slant + 1)
    lines[2, middle + steps, middle + steps] = lines[3, middle + steps, middle - steps] = 1
    along = [
        _blur(cv2.filter2D(pattern, -1, line / line.sum()) ** 2, max(2.0, longest * 0.03))
        for line in lines
    ]
    return np.maximum(*along[:2]) / (np.maximum(*along[2:]) + 1e-6)


def _apart(one: np.ndarray, other: np.ndarray) -> np.ndarray:
    return np.linalg.norm(one - other, axis=2)


def _blur(values: np.ndarray, size: float) -> np.ndarray:
    return cv2.GaussianBlur(values.astype(np.float32), (0, 0), size)

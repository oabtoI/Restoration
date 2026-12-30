"""Fill holes in a painting so that its shapes carry on: a jaw, a shoulder, the fold of a sleeve.

LaMa, the app's usual fill, spreads nearby colours and textures. It doesn't know what a chin is.
The painting model does, so it can continue one across bare canvas. What it paints is a guess.

The two work together. LaMa goes first, so that the model starts from the right colours. Given
the bare canvas itself, the model takes it for part of the picture and paints more of it.

Only the holes change. Paint that survives between them, however small, stays and steers the
result: the difference between it and the model's version of the same spot is carried into the
holes around it, so that colours meet without a seam.
"""

from collections.abc import Callable

import cv2
import numpy as np
from scipy.spatial import cKDTree

from restoration.style.rebuild import MULTIPLE, Painter, Rebuilt, _resize, window
from restoration.style.surface import add_surface

# Never mention damage here, not even to say that it's gone: the model then paints flaking paint.
SENTENCE = (
    "An old master painting, calm and muted. Matte paint, quiet light, and the same brushwork, "
    "colours and level of detail everywhere."
)
NEAR = (0.002, 0.006, 0.014, 0.032)  # how far colours are carried, as shares of the longest side
WORN = 0.3  # inside an outline, count paint as lost where this share of its surroundings is
TONES = 0.1  # how broad the tones taken from LaMa are, as a share of the loss's width
LEAN = 0.5  # how far their lightness is followed. LaMa blurs shapes, but its tones are safer
ALIKE = 20  # LaMa's tones count for little where their lightness is further off than this
REACH = 0.3  # paint this near a loss lends it its colours, as a share of the loss's width
MOST = 60  # a larger difference in colour is an edge that has moved, not a wrong tone


def fill_holes(
    photo: np.ndarray,
    holes: np.ndarray,
    first: np.ndarray,
    painter: Painter,
    *,
    sentence: str = SENTENCE,
    seed: int = 0,
    side: int = 768,
    own: np.ndarray | None = None,
    view: tuple[slice, slice] | None = None,
) -> Rebuilt:
    """Repaint where `holes` is True, starting from `first`, the photo as LaMa filled it.

    `side` is the longest side of what the model works on. `own` marks the paint whose colours
    may be carried into the holes. Without it, that is all paint. `view` is the part of the photo
    that the model sees, which must hold all holes. Without it, that is the holes and a margin.
    """
    if holes.dtype != bool or holes.shape != photo.shape[:2]:
        raise ValueError("holes must be True or False for every pixel of the photo")
    if first.shape != photo.shape:
        raise ValueError("first must be the same size as the photo")
    if not holes.any():
        return Rebuilt(photo.copy(), np.zeros_like(holes))
    view = view or window(holes, MULTIPLE)
    small, small_holes = _resize(first[view], holes[view], side)
    painted = painter(small, small_holes, sentence, None, seed)
    height, width = holes[view].shape
    way = cv2.INTER_AREA if width < painted.shape[1] else cv2.INTER_CUBIC
    whole = photo.copy()
    whole[view] = cv2.resize(painted, (width, height), interpolation=way)
    result = photo.copy()
    tones = None if own is None else own[view]
    joined = join(photo[view], whole[view], holes[view], tones)
    result[view] = lean(joined, first[view], holes[view], tones)
    return Rebuilt(add_surface(result, holes, own, seed), holes.copy())


def join(
    photo: np.ndarray, painted: np.ndarray, holes: np.ndarray, own: np.ndarray | None = None
) -> np.ndarray:
    """Put `painted` into the holes, shifted to the colours of the paint that survives nearby.

    `painted` must also cover the paint around the holes, because the two are compared there.
    With `own`, only the paint that it marks is compared.
    """
    known = (~holes if own is None else ~holes & own).astype(np.float32)
    old, new = photo.astype(np.float32), painted.astype(np.float32)
    apart = (old - new).clip(-MOST, MOST) * known[..., None]
    shift, done = np.zeros_like(new), np.zeros_like(known)
    # The nearest paint counts most. Look further away only where there is none.
    for share in NEAR:
        size = max(1.0, share * max(holes.shape))
        weight = cv2.GaussianBlur(known, (0, 0), size)
        carried = cv2.GaussianBlur(apart, (0, 0), size) / np.maximum(weight, 1e-4)[..., None]
        trust = (4 * weight).clip(0, 1) * (1 - done)
        shift += carried * trust[..., None]
        done += trust
    edge = (2 * cv2.GaussianBlur(holes.astype(np.float32), (0, 0), 0.8)).clip(0, 1) * holes
    mixed = old * (1 - edge[..., None]) + (new + shift) * edge[..., None]
    return np.where(holes[..., None], mixed.clip(0, 255).round(), old).astype(np.uint8)


def lean(
    painted: np.ndarray, first: np.ndarray, holes: np.ndarray, own: np.ndarray | None = None
) -> np.ndarray:
    """Hold what was painted in the holes to the painting's own colours. Its shapes stay.

    The model likes bright, warm, glossy paint: pink cheeks on a grey face. So the broad lightness
    moves part of the way to that of `first`, and the broad colour all the way. Then every spot
    takes its colour from the paint near the holes that comes closest to it. The price is that a
    colour found only inside the holes, such as red lips, comes out duller than it was.
    With `own`, only the paint that it marks lends its colour.
    """
    if not holes.any():
        return painted.copy()
    width = float(np.sqrt(holes.sum()))
    size = max(1.0, TONES * width)
    inside = holes.astype(np.float32)[..., None]
    weight = np.maximum(cv2.GaussianBlur(inside, (0, 0), size), 1e-4)[..., None]
    lab = _lab(painted)
    apart = cv2.GaussianBlur((_lab(first) - lab) * inside, (0, 0), size) / weight
    # Much lighter or darker than `first` means another shape, such as a cheek where LaMa smeared
    # the background. Its colours don't belong there.
    agree = np.exp(-((apart[..., :1] / ALIKE) ** 2))
    moved = (lab + agree * apart * np.float32([LEAN, 1, 1]))[holes]

    away = cv2.distanceTransform((~holes).astype(np.uint8), cv2.DIST_L2, 5)
    # The blur below mixes in paint up to 5 pixels away, which must not come from the holes.
    around = (away > 5) & (away <= max(8.0, REACH * width))
    if own is not None:
        around &= own
    if around.any():
        # Slightly blurred, so that single grains of paint don't count as colours.
        paint = cv2.GaussianBlur(_lab(painted), (0, 0), 1.5)[around]
        paint = np.random.default_rng(0).permutation(paint)[:20_000]
        unlike = np.float32([0.5, 1, 1])  # lightness counts half
        alike = min(24, len(paint))
        _, nearest = cKDTree(paint * unlike).query(moved * unlike, k=alike, workers=-1)
        moved[:, 1:] = paint[nearest.reshape(len(moved), alike)][..., 1:].mean(axis=1)
    result = painted.copy()
    back = cv2.cvtColor(moved[None].astype(np.float32), cv2.COLOR_LAB2RGB)[0]
    result[holes] = (back * 255).clip(0, 255).round()
    return result


def _lab(picture: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(picture.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def fill_parts(
    photo: np.ndarray,
    holes: np.ndarray,
    parts: list[np.ndarray],
    fill: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Fill each outlined part from its own paint only, and the other holes from all paint.

    A part is what a person outlined as one thing: the hair, or the background beside it. Without
    outlines, hair spreads over the background and skin into the hair. Returns the filled photo and
    every pixel that was filled. The filled area is larger than `holes` inside the parts: specks of
    paint in badly worn spots are stained by the canvas, and mislead the fill.
    """
    if any(part.dtype != bool or part.shape != holes.shape for part in parts):
        raise ValueError("every part must be True or False for every pixel of the photo")
    longest = max(holes.shape)
    worn = cv2.GaussianBlur(holes.astype(np.float32), (0, 0), max(1.0, 0.0085 * longest)) > WORN
    result, filled = photo.copy(), np.zeros_like(holes)
    left = np.ones_like(holes)
    for part in parts:
        own = part & left  # where two outlines overlap, the first one counts
        left &= ~part
        lost = (holes | worn) & own
        paint = own & ~lost
        if not lost.any():
            continue
        if not paint.any():
            lost, paint = holes & own, own & ~holes  # stained paint is better than none
        if not lost.any() or not paint.any():
            left |= own  # no paint of its own to go by
            continue
        view = window(lost, 1)
        hidden = _hide(photo[view], own[view], paint[view]) if paint[view].any() else photo[view]
        result[view][lost[view]] = fill(hidden, lost[view])[lost[view]]
        filled |= lost
    rest = holes & left
    if rest.any():
        result[rest] = fill(photo, holes)[rest]
        filled |= rest
    return result, filled


def fill_and_paint(
    photo: np.ndarray,
    holes: np.ndarray,
    parts: list[np.ndarray],
    fill: Callable[[np.ndarray, np.ndarray], np.ndarray],
    painter: Painter,
    *,
    choose: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    frame: Callable[[np.ndarray, np.ndarray], tuple[slice, slice] | None] | None = None,
    sentence: str = SENTENCE,
    seed: int = 0,
) -> Rebuilt:
    """The whole recipe: LaMa for specks and scratches, the painting model for the large losses.

    The model doesn't keep to an outline that it's only shown. So it paints one part at a time,
    while everything outside that part is locked. `choose` can leave more of the large losses to
    LaMa, as `choose.for_the_painter` does. Without it, the model paints them all.
    `frame` says how much of the photo the model sees, as `choose.whole_face` does.
    """
    first, filled = fill_parts(photo, holes, parts, fill)
    large = large_losses(holes)
    if choose is not None:
        large = choose(first, filled & large)
    result = first.copy()
    left = np.ones_like(holes)
    areas = []
    for part in parts:
        areas.append(part & left)
        left &= ~part
    for own in (*areas, left):
        lost = filled & own & large
        if not lost.any():
            continue
        view = None if frame is None else frame(first, lost)
        painted = fill_holes(
            result, lost, result, painter, sentence=sentence, seed=seed, own=own, view=view
        )
        result = painted.picture
    return Rebuilt(result, filled)


def large_losses(holes: np.ndarray) -> np.ndarray:
    """Badly worn spots with some room around them, but not lone specks and scratches."""
    size = max(1.0, 0.0085 * max(holes.shape))
    worn = cv2.GaussianBlur(holes.astype(np.float32), (0, 0), size) > WORN
    reach = 2 * round(1.5 * size) + 1
    return cv2.dilate(worn.astype(np.uint8), np.ones((reach, reach), np.uint8)) > 0


def _hide(photo: np.ndarray, own: np.ndarray, paint: np.ndarray) -> np.ndarray:
    """Cover everything outside the part with the part's nearest paint."""
    kind = cv2.DIST_LABEL_PIXEL
    _, label = cv2.distanceTransformWithLabels(
        (~paint).astype(np.uint8), cv2.DIST_L2, 5, labelType=kind
    )
    rows, columns = np.nonzero(paint)
    place = np.zeros(label.max() + 1, np.int64)
    place[label[paint]] = np.arange(len(rows))
    nearest = photo[rows[place[label]], columns[place[label]]]
    soft = cv2.GaussianBlur(nearest, (0, 0), max(1.0, 0.02 * max(own.shape)))
    return np.where(own[..., None], photo, soft)

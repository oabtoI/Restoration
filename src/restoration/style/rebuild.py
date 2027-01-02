"""Rebuild an approved area whose paint is truly gone, in the style of the same painting.

    python -m restoration.style.rebuild photo.png --area hair.png --clean clean.png

`--area` and `--clean` are black and white pictures the size of the photo. White marks what may be
repainted, and good paint to learn from. Every result is a guess, and says so in its file.
"""

import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from PIL.PngImagePlugin import PngInfo

from restoration.style.finish import finish

Painter = Callable[[np.ndarray, np.ndarray, str, np.ndarray | None, int], np.ndarray]

LABEL = "Guess: this paint was gone. An AI model painted in something believable."
# Asking for "no gloss" made the hair glossier. Describing dry, chalky paint worked better.
HAIR = (
    "An old oil portrait on canvas with worn paint. Repaint the hair in loose, flat, chalky oil "
    "paint: {look}. Broad, dry brushstrokes in close, muted colours that melt softly into each "
    "other and into the background. The canvas weave shows through. Keep the hairstyle, its "
    "outline and the light."
)
MATCH = " Match the brushwork and paint surface of the second picture."
MULTIPLE = 16  # the model needs sides that divide by this
MARGIN = 0.25  # how much of the painting around the area the model sees, as a share of its size
REFERENCE_SIDE = 512


@dataclass(frozen=True)
class Rebuilt:
    picture: np.ndarray
    guessed: np.ndarray  # True where the picture now shows a guess


def rebuild(
    photo: np.ndarray,
    mask: np.ndarray,
    healthy: np.ndarray,
    sentence: str,
    painter: Painter,
    *,
    seed: int = 0,
    side: int = 1024,
    light: float = 0.5,
    use_reference: bool = False,
) -> Rebuilt:
    """Repaint where `mask` is True. `healthy` marks good paint in the same photo.

    `side` is the longest side of the picture the model works on. `use_reference` also shows it
    the largest clean square of this painting, to copy the brushwork from. It is off because it
    didn't help in our test.
    """
    for name, area in (("mask", mask), ("healthy", healthy)):
        if area.dtype != bool or area.shape != photo.shape[:2]:
            raise ValueError(f"{name} must be True or False for every pixel of the photo")
    if not mask.any():
        return Rebuilt(photo.copy(), np.zeros_like(mask))
    healthy = healthy & ~mask
    reference = clean_square(photo, healthy) if use_reference else None
    view = window(mask, MULTIPLE)
    small_photo, small_mask = _resize(photo[view], mask[view], side)
    # Resizing skips pixels, so take every spot of the mask along, however small.
    share = cv2.resize(
        mask[view].astype(np.float32), small_mask.shape[::-1], interpolation=cv2.INTER_AREA
    )
    small_mask |= share > 0
    if reference is not None:
        sentence += MATCH
    painted = painter(small_photo, small_mask, sentence, reference, seed)
    height, width = mask[view].shape
    painted = fit(painted, (width, height))
    whole = photo.copy()
    whole[view] = painted
    picture = finish(whole, photo, mask, healthy, light)
    # The whole area counts as a guess, even a pixel that happens to match the photo.
    return Rebuilt(picture, mask.copy())


def fit(picture: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    smaller = size[0] < picture.shape[1]
    return cv2.resize(picture, size, interpolation=cv2.INTER_AREA if smaller else cv2.INTER_CUBIC)


def window(mask: np.ndarray, least: int = 1) -> tuple[slice, slice]:
    """The part of the picture that holds the mask, with some painting around it."""
    ys, xs = np.where(mask)
    room = max(least, round(MARGIN * max(np.ptp(ys), np.ptp(xs)) + 1))
    return tuple(
        slice(max(0, int(at.min()) - room), min(length, int(at.max()) + 1 + room))
        for at, length in ((ys, mask.shape[0]), (xs, mask.shape[1]))
    )


def clean_square(photo: np.ndarray, healthy: np.ndarray) -> np.ndarray | None:
    """The largest square of only healthy paint, or None if there isn't a useful one."""
    # Distance to the nearest unhealthy pixel or picture edge, counted in square rings.
    room = cv2.distanceTransform(np.pad(healthy, 1).astype(np.uint8), cv2.DIST_C, 3)[1:-1, 1:-1]
    y, x = np.unravel_index(room.argmax(), room.shape)
    half = int(room[y, x]) - 1
    if half < 32:
        return None
    square = photo[y - half : y + half, x - half : x + half]
    return cv2.resize(square, (REFERENCE_SIDE, REFERENCE_SIDE), interpolation=cv2.INTER_CUBIC)


def _resize(photo: np.ndarray, mask: np.ndarray, side: int) -> tuple[np.ndarray, np.ndarray]:
    height, width = mask.shape
    scale = side / max(height, width)
    size = tuple(max(MULTIPLE, round(n * scale / MULTIPLE) * MULTIPLE) for n in (width, height))
    way = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    small = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    return cv2.resize(photo, size, interpolation=way), small


def save(rebuilt: Rebuilt, path: Path, details: dict) -> None:
    """Save the picture with its label inside the file, and a map of the guessed area beside it."""
    note = PngInfo()
    note.add_text("Comment", LABEL)
    note.add_text("Restoration", json.dumps(details))
    path = path.with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rebuilt.picture).save(path, pnginfo=note)
    guessed = Image.fromarray(rebuilt.guessed.astype(np.uint8) * 255)
    guessed.save(path.with_name(f"{path.stem}-guessed.png"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild lost hair in the painting's style")
    parser.add_argument("photo", type=Path)
    parser.add_argument("--area", type=Path, required=True)
    parser.add_argument("--clean", type=Path, required=True)
    parser.add_argument("--look", default="dark brown, softly waved")
    parser.add_argument("--versions", type=int, default=1)
    parser.add_argument("--side", type=int, default=1024)
    parser.add_argument("--out", type=Path, default=Path("outputs/style"))
    given = parser.parse_args()
    from restoration.style.painter import MODEL, paint

    # A phone stores how to turn the photo in a tag.
    photo = np.asarray(ImageOps.exif_transpose(Image.open(given.photo)).convert("RGB"))
    area, clean = (np.asarray(Image.open(p).convert("L")) > 127 for p in (given.area, given.clean))
    sentence = HAIR.format(look=given.look)
    for seed in range(given.versions):
        result = rebuild(photo, area, clean, sentence, paint, seed=seed, side=given.side)
        path = given.out / f"{given.photo.stem}-{seed + 1}.png"
        save(result, path, {"model": MODEL, "sentence": sentence, "seed": seed})
        print("Saved", path, flush=True)


if __name__ == "__main__":
    main()

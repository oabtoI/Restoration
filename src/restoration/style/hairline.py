"""Blend the line where rebuilt hair meets the skin.

    python -m restoration.style.hairline portrait-5.png --strip strip.png --area hair.png

A marked area has a hard outline, so the rebuilt hair can stop in a straight line. This repaints
only a thin strip across that line, which covers a little hair and a little skin. The strip is a
guess too, so a person has to approve it, and it is added to the saved map of guessed paint.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from restoration.style.rebuild import MULTIPLE, Painter, Rebuilt, _resize, save, window

HAIRLINE = (
    "An old oil portrait on canvas. The hair, {colour}, is brushed back from the forehead and "
    "temple. At the hairline it thins into soft, uneven wisps, painted in dry, chalky oil paint, "
    "that let the pale skin show through."
)
FADE = 0.0055  # how far into the strip the new paint fades in, as a share of the longest side


def soften(
    rebuilt: Rebuilt,
    strip: np.ndarray,
    painter: Painter,
    *,
    colour: str = "dark brown",
    seed: int = 0,
    side: int = 768,
) -> Rebuilt:
    """Repaint where `strip` is True and fade it into the paint on both sides.

    `finish` isn't used here. It evens out strong contrast, and in a strip this thin the change
    from dark hair to pale skin is all there is, so it leaves a flat brown band.
    """
    picture = rebuilt.picture
    if strip.dtype != bool or strip.shape != picture.shape[:2]:
        raise ValueError("strip must be True or False for every pixel of the picture")
    if not strip.any():
        return rebuilt
    view = window(strip, MULTIPLE)
    small, small_strip = _resize(picture[view], strip[view], side)
    painted = painter(small, small_strip, HAIRLINE.format(colour=colour), None, seed)
    height, width = strip[view].shape
    painted = cv2.resize(painted, (width, height), interpolation=cv2.INTER_AREA)
    whole = picture.copy()
    whole[view] = painted
    result = fade_in(picture, strip, whole, max(strip.shape))
    return Rebuilt(result, rebuilt.guessed | strip)


def fade_in(
    picture: np.ndarray, strip: np.ndarray, painted: np.ndarray, longest: int
) -> np.ndarray:
    """Put `painted` into the strip, fading at its edges. Nothing outside the strip changes.

    `longest` is the longest side of the whole photo, because `picture` may be only a part of it.
    """
    depth = cv2.distanceTransform(strip.astype(np.uint8), cv2.DIST_L2, 5)
    share = (depth / max(3, FADE * longest)).clip(0, 1)
    share = (share * share * (3 - 2 * share))[..., None]
    return (picture * (1 - share) + painted * share).round().astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Blend the edge of rebuilt hair into the skin")
    parser.add_argument("picture", type=Path, help="the rebuilt picture you picked")
    parser.add_argument("--strip", type=Path, required=True, help="white where it may repaint")
    parser.add_argument("--area", type=Path, required=True, help="the hair that was rebuilt")
    parser.add_argument("--colour", default="dark brown")
    parser.add_argument("--versions", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("outputs/style"))
    given = parser.parse_args()
    from restoration.style.painter import MODEL, paint

    picture = np.asarray(Image.open(given.picture).convert("RGB"))
    strip, area = (np.asarray(Image.open(p).convert("L")) > 127 for p in (given.strip, given.area))
    for seed in range(given.versions):
        result = soften(Rebuilt(picture, area), strip, paint, colour=given.colour, seed=seed)
        path = given.out / f"{given.picture.stem}-hairline-{seed + 1}.png"
        sentence = HAIRLINE.format(colour=given.colour)
        save(result, path, {"model": MODEL, "sentence": sentence, "seed": seed})
        print("Saved", path, flush=True)


if __name__ == "__main__":
    main()

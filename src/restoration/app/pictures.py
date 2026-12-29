"""Turn pictures and maps into files, at full size or at the size used on screen."""

import cv2
import numpy as np

SHOWN_SIDE = 1600  # the size used on screen. Downloads use the full size


def shown_size(image: np.ndarray) -> tuple[int, int]:
    height, width = image.shape[:2]
    scale = min(1.0, SHOWN_SIDE / max(height, width))
    return round(width * scale), round(height * scale)


def for_screen(image: np.ndarray) -> bytes:
    return encode(cv2.resize(image, shown_size(image), interpolation=cv2.INTER_AREA), ".jpg")


def map_for_screen(where: np.ndarray, background: np.ndarray | None = None) -> bytes:
    """The numbered marks as a picture: the number is red + 256 * green + 65536 * blue."""
    blocks = shrink_map(where, background)
    colours = np.stack([blocks & 255, blocks >> 8 & 255, blocks >> 16 & 255], axis=-1)
    return encode(colours.astype(np.uint8), ".png")


def shrink_map(where: np.ndarray, background: np.ndarray | None = None) -> np.ndarray:
    """A map of numbers at the size used on screen. `background` is True on large, soft areas."""
    width, height = shown_size(where)
    # Take the largest number in each block, so that thin cracks and specks don't disappear.
    tall, wide = where.shape
    behind = np.zeros(where.shape, bool) if background is None else background
    blocks = np.zeros((height, width), np.int32)
    # Those go first, so that a thin crack on top of one still shows.
    for layer in (np.where(behind, where, 0), np.where(behind, 0, where)):
        found = np.zeros_like(blocks)
        rows, cols = np.nonzero(layer)
        np.maximum.at(found, (rows * height // tall, cols * width // wide), layer[rows, cols])
        blocks = np.where(found > 0, found, blocks)
    return blocks


def encode(image: np.ndarray, kind: str) -> bytes:
    options = [cv2.IMWRITE_JPEG_QUALITY, 92] if kind == ".jpg" else []
    return cv2.imencode(kind, image[..., ::-1], options)[1].tobytes()

"""The areas to mark: which paintings they come from, and where marks are stored.

Marks use ARTeFACT's class numbers, so they can be scored with the same code. Pixels marked
"not sure" are stored as background, which is never scored.
"""

import json
import os
import ssl
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import certifi
import numpy as np
from PIL import Image, ImageDraw

from restoration.labels import BACKGROUND, CLEAN

CROPS_PATH = Path("splits/marking_crops.json")
MARKS_DIR = Path("data/marks")
PAINTINGS_DIR = Path("data/met")
IMAGE_URL = "https://storage.googleapis.com/gcs-public-data--met/{object_id}/0.jpg"

SPECK, DIRT, STAIN, NOT_SURE = 3, 6, 10, BACKGROUND
WHOLE_SIZE = 1600  # longest side, in pixels, of the picture of the whole painting

ALLOWED = (CLEAN, SPECK, DIRT, STAIN, NOT_SURE)


@dataclass(frozen=True)
class Crop:
    """A square area of one painting. `size` is its width and height in pixels."""

    id: str
    object_id: int
    title: str
    artist: str
    x: int
    y: int
    size: int

    @property
    def marks_path(self) -> Path:
        return MARKS_DIR / f"{self.id}.png"


def read_crops(path: Path = CROPS_PATH) -> list[Crop]:
    return [Crop(**crop) for crop in json.loads(path.read_text(encoding="utf-8"))["crops"]]


def load_painting(object_id: int) -> Image.Image:
    """Open a painting, downloading it once from The Met's public bucket."""
    path = PAINTINGS_DIR / f"{object_id}.jpg"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        # Python from python.org on a Mac has no security certificates of its own.
        security = ssl.create_default_context()
        security.load_verify_locations(certifi.where())
        url = IMAGE_URL.format(object_id=object_id)
        with urllib.request.urlopen(url, timeout=60, context=security) as response:
            _write_safely(path, response.read())
    return Image.open(path).convert("RGB")


def load_crop(crop: Crop) -> Image.Image:
    box = (crop.x, crop.y, crop.x + crop.size, crop.y + crop.size)
    return load_painting(crop.object_id).crop(box)


def load_whole(crop: Crop) -> Image.Image:
    """The whole painting, shrunk to fit a screen, with a box around the area to mark."""
    painting = load_painting(crop.object_id)
    scale = min(1.0, WHOLE_SIZE / max(painting.size))
    whole = painting.resize([round(side * scale) for side in painting.size])
    corners = (crop.x, crop.y, crop.x + crop.size, crop.y + crop.size)
    box = [round(corner * scale) for corner in corners]
    line = max(3, max(whole.size) // 130)
    draw = ImageDraw.Draw(whole)
    # A white line edged with black shows up on both dark and light paintings.
    draw.rectangle(box, outline="black", width=2 * line)
    draw.rectangle(box, outline="white", width=line)
    return whole


def save_marks(crop: Crop, marks: np.ndarray) -> None:
    if marks.shape != (crop.size, crop.size) or marks.dtype != np.uint8:
        raise ValueError(f"marks must be {crop.size} x {crop.size} whole numbers from 0 to 255")
    if not np.isin(marks, ALLOWED).all():
        raise ValueError("marks contain an unknown class number")
    crop.marks_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = crop.marks_path.with_suffix(".tmp")
    Image.fromarray(marks).save(temporary, format="PNG")
    os.replace(temporary, crop.marks_path)


def load_marks(crop: Crop) -> np.ndarray | None:
    """The saved marks, or None if this area has not been marked yet."""
    if not crop.marks_path.exists():
        return None
    return np.asarray(Image.open(crop.marks_path))


def _write_safely(path: Path, data: bytes) -> None:
    """Write to a temporary file first, so a broken download never looks finished."""
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)

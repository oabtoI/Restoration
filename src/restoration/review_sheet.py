"""Save each painting next to its labels, to check the labels by eye.

python -m restoration.review_sheet
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from restoration.data.artefact import load, read_index
from restoration.labels import GROUPS, UNGROUPED, group_mask

COLOURS = {  # RGB
    "missing_paint": (230, 60, 50),
    "thin_lines": (40, 120, 255),
    "surface_marks": (250, 190, 0),
}
UNGROUPED_COLOUR = (190, 60, 220)


def shrink_mask(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Shrink a mask without losing cracks: keep a pixel if any damage fell inside it."""
    small = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    return small > 0


def side_by_side(image: np.ndarray, labels: np.ndarray, height: int = 900) -> np.ndarray:
    size = (max(1, round(image.shape[1] * height / image.shape[0])), height)
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    marked = small.copy()
    masks = {COLOURS[g]: group_mask(labels, g) for g in GROUPS}
    masks[UNGROUPED_COLOUR] = np.isin(labels, UNGROUPED)
    for colour, mask in masks.items():
        where = shrink_mask(mask, size)
        marked[where] = (0.35 * marked[where] + 0.65 * np.array(colour)).astype(np.uint8)
    return np.hstack([small, np.full((height, 12, 3), 255, np.uint8), marked])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Save paintings beside their labels")
    parser.add_argument("--out", type=Path, default=Path("outputs/review"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    for record in (r for r in read_index() if r.is_painting):
        sheet = side_by_side(*load(record))
        cv2.imwrite(str(out / f"{record.id}.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print(f"Saved to {out}. Red: missing paint, blue: thin lines, yellow: surface marks")

"""Outline the thing a person clicks on, with SAM 2.

SAM 2 is a ready-made model from Meta (Apache 2.0). It outlines whatever is under the click, but it
doesn't know what damage is, so a person always decides whether to repair the outlined area.

Reading the painting takes a second or two and happens once, as does each close-up. Every
other click is quick.
"""

from functools import lru_cache

import cv2
import numpy as np
import torch

from restoration.baselines.unusualness import MEAN, STD
from restoration.device import DEVICE

MODELS = {  # pinned so results can be reproduced
    "facebook/sam2.1-hiera-tiny": "de431c4043854a71d8101e17995dfe596bf101a5",
    "facebook/sam2.1-hiera-small": "ee5bba1d82bb8749febdf90f45e84b687142ba03",
    "facebook/sam2.1-hiera-base-plus": "b7320756a13354e7530a63935656d35b2f91a290",
}
MODEL = "facebook/sam2.1-hiera-small"
SIDE = 1024  # SAM 2 always looks at a square of this many pixels
GAP = 0.004  # holes and threads narrower than this share of the longest side are tidied away

CLOSE_UP = 3  # the close-up is this many times smaller than the painting
SAME = 0.85  # outlines that overlap more than this are shown once
SOFT_EDGE = 3  # an outline grows by this many pixels on screen, to cover the soft edge of damage

Click = tuple[float, float, bool]  # x, y, and whether to include that spot


@lru_cache(maxsize=1)
def load_sam(name: str = MODEL):
    from transformers import Sam2Model
    from transformers.utils import logging

    before = logging.get_verbosity()
    logging.set_verbosity_error()  # it warns that the file also holds parts for video, unused here
    try:
        return Sam2Model.from_pretrained(name, revision=MODELS[name]).eval().to(DEVICE)
    finally:
        logging.set_verbosity(before)


def soften(outline: np.ndarray) -> np.ndarray:
    """The outline as the app shows and repairs it: a little wider than SAM 2 drew it."""
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * SOFT_EDGE + 1,) * 2)
    return cv2.dilate(outline.astype(np.uint8), brush) > 0


class View:
    """One rectangle of a painting that SAM 2 has read. SAM 2 shrinks it to a square."""

    def __init__(self, model, image: np.ndarray, box: tuple[int, int, int, int]) -> None:
        self.model, self.box = model, box
        left, top, width, height = box
        part = image[top : top + height, left : left + width]
        how = cv2.INTER_AREA if max(width, height) > SIDE else cv2.INTER_LINEAR
        square = cv2.resize(part, (SIDE, SIDE), interpolation=how)
        pixels = (square.astype(np.float32) / 255 - MEAN) / STD
        batch = torch.from_numpy(pixels.transpose(2, 0, 1).copy())[None].to(DEVICE)
        with torch.inference_mode():
            self.features = model.get_image_embeddings(batch)

    def holds(self, clicks: list[Click]) -> bool:
        left, top, width, height = self.box
        return all(left <= x < left + width and top <= y < top + height for x, y, _ in clicks)

    def ask(self, clicks: list[Click]) -> tuple[np.ndarray, np.ndarray]:
        """Three rough outlines, each a 256 x 256 map that is above 0 inside, and how sure it is."""
        left, top, width, height = self.box
        spots = (np.array([c[:2] for c in clicks]) - [left, top]) * [SIDE / width, SIDE / height]
        with torch.inference_mode():
            found = self.model(
                image_embeddings=self.features,
                input_points=torch.tensor(spots, dtype=torch.float32, device=DEVICE)[None, None],
                input_labels=torch.tensor([[[int(c[2]) for c in clicks]]], device=DEVICE),
            )
        return found.pred_masks[0, 0].cpu().numpy(), found.iou_scores[0, 0].cpu().numpy()


class Outliner:
    """One painting, ready for clicks.

    SAM 2 looks at the whole painting, where small damage almost disappears, and also at a close-up
    around the first click. The close-up takes a second to read, and later clicks near it reuse it.
    """

    def __init__(self, model, image: np.ndarray, zoom: bool = True) -> None:
        self.model, self.image, self.zoom = model, image, zoom
        height, width = image.shape[:2]
        self.whole = View(model, image, (0, 0, width, height))
        self.close: View | None = None

    def outline(
        self, clicks: list[Click], size: tuple[int, int] | None = None
    ) -> tuple[list[np.ndarray], int]:
        """Outline what the clicks point at. Each click is x, y and whether to include that spot.

        Returns True-or-False masks from smallest to largest, and which of them fits best. The masks
        are `size` (width, height), or as big as the painting.
        """
        height, width = self.image.shape[:2]
        size = size or (width, height)
        views = [self.whole]
        if self.zoom:
            box = _around(clicks[0], width, height)
            if self.close is None or self.close.box != box:
                self.close = View(self.model, self.image, box)
            if self.close.holds(clicks):
                views.insert(0, self.close)
        scale = np.array([size[0] / width, size[1] / height])
        inside = [tuple(np.array([x, y]) * scale) for x, y, include in clicks if include]
        found = []  # the close-up's outlines come first
        for view in views:
            for rough, sure in zip(*view.ask(clicks), strict=True):
                mask = tidy(_put_back(rough, view.box, scale, size), inside)
                cut_off = view is self.close and _touches_edge(mask, view.box, scale, size)
                if mask.any() and not cut_off:
                    found.append((view is self.close, float(sure), mask))
        # The surest close-up is the best guess for damage. Drop outlines that look almost the same.
        found.sort(key=lambda f: f[:2], reverse=True)
        kept: list[np.ndarray] = []
        for _, _, mask in found:
            if all((mask & k).sum() < SAME * (mask | k).sum() for k in kept):
                kept.append(mask)
        if not kept:
            return [np.zeros(size[::-1], bool)], 0
        order = sorted(range(len(kept)), key=lambda n: int(kept[n].sum()))
        return [kept[n] for n in order], order.index(0)


def _around(click: Click, width: int, height: int) -> tuple[int, int, int, int]:
    """A close-up with the click in the middle, or as near as the edge of the painting allows."""
    side = max(1, round(max(width, height) / CLOSE_UP))
    wide, tall = min(side, width), min(side, height)
    left = min(max(0, int(click[0]) - wide // 2), width - wide)
    top = min(max(0, int(click[1]) - tall // 2), height - tall)
    return left, top, wide, tall


def _put_back(rough: np.ndarray, box, scale: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Enlarge a rough outline and put it where its view was."""
    left, top, right, bottom = _corners(box, scale, size)
    mask = np.zeros(size[::-1], bool)
    mask[top:bottom, left:right] = cv2.resize(rough, (right - left, bottom - top)) > 0
    return mask


def _corners(box, scale: np.ndarray, size: tuple[int, int]) -> tuple[int, int, int, int]:
    left, top = (int(v) for v in np.floor(np.array(box[:2]) * scale))
    right, bottom = (int(v) for v in np.ceil((np.array(box[:2]) + box[2:]) * scale))
    return left, top, max(left + 1, min(right, size[0])), max(top + 1, min(bottom, size[1]))


def _touches_edge(mask: np.ndarray, box, scale: np.ndarray, size: tuple[int, int]) -> bool:
    """True if the outline runs into the side of its close-up, so part of it is out of view."""
    left, top, right, bottom = _corners(box, scale, size)
    part = mask[top:bottom, left:right]
    return bool(
        (left > 0 and part[:, :2].any())
        or (top > 0 and part[:2].any())
        or (right < size[0] and part[:, -2:].any())
        or (bottom < size[1] and part[-2:].any())
    )


def tidy(mask: np.ndarray, clicks: list[tuple[float, float]]) -> np.ndarray:
    """Close pinholes, and keep only the pieces that were clicked.

    SAM 2 often adds things that look alike, such as the hands after a click on the face. Leaving
    them out means nothing far from a click is ever picked. A second click adds them.
    """
    side = max(3, round(max(mask.shape) * GAP) | 1)
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))
    solid = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, brush)
    _, names = cv2.connectedComponents(cv2.morphologyEx(solid, cv2.MORPH_OPEN, brush))
    if not names.any():  # too small or thin to survive being opened
        _, names = cv2.connectedComponents(solid)
    wanted = set()
    for x, y in clicks:
        left, top = max(0, int(x) - side), max(0, int(y) - side)
        near = names[top : int(y) + side + 1, left : int(x) + side + 1]
        rows, cols = np.nonzero(near)
        if len(rows):
            closest = np.argmin((rows + top - y) ** 2 + (cols + left - x) ** 2)
            wanted.add(int(near[rows[closest], cols[closest]]))
    return np.isin(names, list(wanted))

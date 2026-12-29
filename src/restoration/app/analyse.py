"""Look at one photo of a painting and suggest what might be damaged.

Nothing is changed here. The result is a list of separate marks for a person to approve or reject.
"""

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

from restoration.baselines.unusualness import load_model
from restoration.detector.model import DetailNet
from restoration.detector.prepare import prepare
from restoration.detector.specks import SpeckNet, find_specks
from restoration.detector.train import predict
from restoration.haze.model import HazeNet, guess_haze
from restoration.repair.restore import EDGE, Haze
from restoration.varnish.colour import NO_VARNISH, Varnish
from restoration.varnish.model import VarnishNet, guess_varnish
from restoration.wear.areas import find_areas

WEIGHTS_DIR = Path(__file__).with_name("weights")
LEVELS = ("careful", "thorough")  # fewest false alarms, or fewest misses
KINDS = ("missing_paint", "thin_lines", "specks")
FADED = "faded_patches"  # found by its own model, and allowed to lie under the other kinds
SMALLEST = {"missing_paint": 30, "thin_lines": 40, "specks": 3}  # pixels of the photo
GROW = {"missing_paint": 3, "thin_lines": 2, "specks": 2}  # repairs need to cover soft edges too
STRIP, MARGIN = 1024, 32  # the speck model reads a big photo in pieces that overlap
CLOSE_UP = 384  # the first half of the features, which is enough to tell areas apart


@dataclass(frozen=True)
class Mark:
    """One separate piece of suspected damage. Its pixels have the value `id` in the map."""

    id: int
    kind: str
    confidence: float  # the model's score, from 0 to 1. It is not a probability.
    box: tuple[int, int, int, int]  # left, top, width, height
    area: int


@dataclass(frozen=True)
class Marks:
    marks: list[Mark]
    map: np.ndarray  # height x width, 0 where nothing was found
    patches: np.ndarray | None = None  # the same for faded patches, including under other marks

    def mask(self, approved: set[int]) -> np.ndarray:
        """True only on the damage a person approved. Faded patches are kept apart."""
        ids = [m.id for m in self.marks if m.id in approved and m.kind != FADED]
        return np.isin(self.map, ids)

    def faded(self, approved: set[int]) -> np.ndarray:
        """True on the whole of each faded patch a person approved, cracks inside it included."""
        if self.patches is None:
            return np.zeros(self.map.shape, bool)
        ids = [m.id for m in self.marks if m.id in approved and m.kind == FADED]
        return np.isin(self.patches, ids)


@dataclass(frozen=True)
class Analysis:
    levels: dict[str, Marks]  # one set of marks for each of LEVELS
    varnish: Varnish
    haze: Haze | None = None
    areas: np.ndarray | None = None  # which large area each pixel is on, from `find_areas`


@dataclass(frozen=True)
class Models:
    backbone: torch.nn.Module
    detectors: list
    speck_models: list
    varnish_models: list
    cutoffs: dict[str, dict[str, float]]  # for each of LEVELS
    haze_models: list = field(default_factory=list)


@lru_cache(maxsize=1)
def load_models() -> Models:
    return Models(
        backbone=load_model(),
        detectors=_load("detector", DetailNet),
        speck_models=_load("specks", SpeckNet),
        varnish_models=_load("varnish", VarnishNet),
        cutoffs=json.loads((WEIGHTS_DIR / "cutoffs.json").read_text()),
        haze_models=_load("haze", HazeNet),
    )


def _load(name: str, network) -> list:
    models = []
    for weights in torch.load(WEIGHTS_DIR / f"{name}.pt"):
        model = network()
        model.load_state_dict({k: v.float() for k, v in weights.items()})
        models.append(model.eval())
    return models


def analyse(image: np.ndarray, models: Models | None = None, say=lambda text: None) -> Analysis:
    models = models or load_models()
    height, width = image.shape[:2]
    say("Looking at the whole painting")
    ready = prepare(models.backbone, image, np.zeros((height, width), np.uint8))
    say("Looking for missing paint and cracks")
    maps = [predict(model, ready) for model in models.detectors]
    scores = {
        kind: cv2.resize(np.mean([m[kind] for m in maps], axis=0), (width, height))
        for kind in ("missing_paint", "thin_lines")
    }
    say("Looking for specks")
    scores["specks"] = np.mean([_specks(m, image) for m in models.speck_models], axis=0)
    say("Checking for yellowed varnish")
    varnish = guess_varnish(models.varnish_models, image) if models.varnish_models else NO_VARNISH
    levels = {level: separate_marks(scores, models.cutoffs[level]) for level in LEVELS}
    areas = find_areas(ready.features[..., :CLOSE_UP], (height, width))
    if not models.haze_models:
        return Analysis(levels, varnish, areas=areas)
    say("Looking for faded patches")
    guesses = [guess_haze(m, models.backbone, image) for m in models.haze_models]
    haze = Haze(*(np.mean(side, axis=0) for side in zip(*guesses, strict=True)))
    levels = {
        level: add_faded(marks, haze.strength, models.cutoffs[level][FADED])
        for level, marks in levels.items()
    }
    return Analysis(levels, varnish, haze, areas)


def add_faded(found: Marks, strength: np.ndarray, cutoff: float) -> Marks:
    """Add each separate patch of haze that is stronger than `cutoff` somewhere."""
    count, names = cv2.connectedComponents((strength >= EDGE).astype(np.uint8))
    best = np.zeros(count, np.float32)
    np.maximum.at(best, names.ravel(), strength.ravel())
    keep = best >= cutoff
    keep[0] = False
    new_id = np.zeros(count, np.int32)
    new_id[keep] = np.arange(keep.sum()) + len(found.marks) + 1
    patches = new_id[names]
    # Damage inside a patch stays on top, so it can still be clicked by itself.
    where = np.where(found.map > 0, found.map, patches)
    areas = np.bincount(names.ravel(), minlength=count)
    marks = [
        Mark(int(new_id[n]), FADED, float(best[n]), (0, 0, 0, 0), int(areas[n]))
        for n in np.flatnonzero(keep)
    ]
    return Marks(found.marks + _with_boxes(marks, patches), where, patches)


def _specks(model: SpeckNet, image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    result = np.zeros((height, width), np.float32)
    for top in range(0, height, STRIP):
        for left in range(0, width, STRIP):
            above, before = max(0, top - MARGIN), max(0, left - MARGIN)
            piece = image[above : top + STRIP + MARGIN, before : left + STRIP + MARGIN]
            found = find_specks(model, piece)[top - above :, left - before :][:STRIP, :STRIP]
            result[top : top + STRIP, left : left + STRIP] = found
    return result


def separate_marks(scores: dict[str, np.ndarray], cutoffs: dict[str, float]) -> Marks:
    """Turn score maps into numbered marks. Where two kinds overlap, the first in KINDS wins."""
    shape = next(iter(scores.values())).shape
    where = np.zeros(shape, np.int32)
    marks = []
    for kind in KINDS:
        found = (scores[kind] >= cutoffs[kind]).astype(np.uint8)
        side = 2 * GROW[kind] + 1
        brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))
        # Growing first joins pieces that nearly touch, so there is less to click.
        count, names = cv2.connectedComponents(cv2.dilate(found, brush))
        sizes = np.bincount(names[found > 0], minlength=count)
        names[where > 0] = 0
        areas = np.bincount(names.ravel(), minlength=count)
        best = np.zeros(count, np.float32)
        np.maximum.at(best, names.ravel(), scores[kind].ravel())
        keep = (sizes >= SMALLEST[kind]) & (areas > 0)
        keep[0] = False
        new_id = np.zeros(count, np.int32)
        new_id[keep] = np.arange(keep.sum()) + len(marks) + 1
        numbered = new_id[names]
        where = np.where(numbered > 0, numbered, where)
        for old in np.flatnonzero(keep):
            marks.append(
                Mark(int(new_id[old]), kind, float(best[old]), (0, 0, 0, 0), int(areas[old]))
            )
    return Marks(_with_boxes(marks, where), where)


def _with_boxes(marks: list[Mark], where: np.ndarray) -> list[Mark]:
    from scipy.ndimage import find_objects

    boxes = find_objects(where, max_label=max((m.id for m in marks), default=0))
    return [Mark(m.id, m.kind, m.confidence, _box(boxes[m.id - 1]), m.area) for m in marks]


def _box(slices: tuple[slice, slice]) -> tuple[int, int, int, int]:
    rows, cols = slices
    return (cols.start, rows.start, cols.stop - cols.start, rows.stop - rows.start)

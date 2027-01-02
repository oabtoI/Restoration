"""Look at one photo of a painting and suggest what might be damaged.

Nothing is changed here. The result is a list of separate marks for a person to approve or reject.
"""

import json
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

from restoration.approvals.describe import describe
from restoration.baselines.unusualness import load_model, patch_features
from restoration.cracks.model import AGREES, CrackNet, crowded, find_cracks
from restoration.detector.model import DetailNet
from restoration.detector.prepare import prepare
from restoration.detector.specks import SpeckNet, find_specks
from restoration.detector.train import predict
from restoration.haze.model import HazeNet, guess_haze
from restoration.repair.restore import EDGE, Haze
from restoration.second_look.flecks import LARGE, Spots, find_spots, worth_asking
from restoration.second_look.lines import narrow, slanted
from restoration.second_look.model import Trees, load_trees, might_be_painted
from restoration.varnish.colour import NO_VARNISH, Varnish
from restoration.varnish.model import VarnishNet, guess_varnish
from restoration.wear.areas import find_areas, join_background
from restoration.wear.model import WearNet, guess_wear

WEIGHTS_DIR = Path(__file__).with_name("weights")
LEVELS = ("careful", "thorough")  # fewest false alarms, or fewest misses
KINDS = ("missing_paint", "thin_lines", "specks")
FADED = "faded_patches"  # found by its own model, and allowed to lie under the other kinds
PAINTED = "might_be_painted"  # suspected damage that looks like brushwork, for a person to decide
CLEAR_LINES = "clear_lines"  # the cut-off above which a crack needs no second opinion
WORN = "worn_paint"  # the same, and split by area, such as the head and the background
SMALLEST = {"missing_paint": 30, "thin_lines": 40, "specks": 3}  # pixels of the photo
GROW = {"missing_paint": 3, "thin_lines": 2, "specks": 2}  # repairs need to cover soft edges too
WORN_EDGE = 0.1  # wear fainter than this is left out of a mark
WORN_SMALLEST = 0.004  # share of the photo
VERY_WORN = 0.4  # with this share of the background worn, suggest repairing all of it
LOOK = 700  # pixels on the longest side when DINOv2 describes the parts of a painting
MOST_MARKED = 0.6  # of the photo. With more than this repaired, there is too little left to copy
ASK_SMALLEST = 12  # pixels, once a doubtful piece has been cut out of a mark
STRIP, MARGIN = 1024, 32  # the speck model reads a big photo in pieces that overlap


@dataclass(frozen=True)
class Mark:
    """One separate piece of suspected damage. Its pixels have the value `id` in the map."""

    id: int
    kind: str
    confidence: float  # the model's score, from 0 to 1. It is not a probability.
    box: tuple[int, int, int, int]  # left, top, width, height
    area: int
    note: str = ""  # why this is suggested, in words for the person
    ask: bool = False  # a large area that may be bare, or may be paint with small spots missing


@dataclass(frozen=True)
class Marks:
    marks: list[Mark]
    map: np.ndarray  # height x width, 0 where nothing was found
    patches: np.ndarray | None = None  # the same for faded patches, including under other marks
    worn: np.ndarray | None = None  # the same for worn paint

    def mask(self, approved: set[int]) -> np.ndarray:
        """True only on the damage a person approved. Faded patches are kept apart."""
        ids = [m.id for m in self.marks if m.id in approved and m.kind not in (FADED, WORN)]
        return np.isin(self.map, ids)

    def faded(self, approved: set[int]) -> np.ndarray:
        """True on the whole of each faded patch a person approved, cracks inside it included."""
        return self._whole(self.patches, FADED, approved)

    def worn_paint(self, approved: set[int]) -> np.ndarray:
        """True on the whole of each worn area a person approved, other damage on it included."""
        return self._whole(self.worn, WORN, approved)

    def _whole(self, layer: np.ndarray | None, kind: str, approved: set[int]) -> np.ndarray:
        if layer is None:
            return np.zeros(self.map.shape, bool)
        return np.isin(layer, [m.id for m in self.marks if m.id in approved and m.kind == kind])

    def still_painted(self, painted: set[int], spots: Spots) -> np.ndarray:
        """True on the sound paint in areas where a person said that only small spots are lost."""
        every, kept = np.zeros(self.map.shape, bool), np.zeros(self.map.shape, bool)
        cracks = np.isin(self.map, [m.id for m in self.marks if m.kind == "thin_lines"])
        for mark in self.marks:
            if mark.ask and mark.id in painted:
                area = self.map == mark.id
                every |= area | (cracks & spots.near(area))
                kept |= spots.inside(area, cracks)
        return every & ~kept

    def background(self) -> np.ndarray:
        """True where the map shows a faded patch or worn paint, with no other mark on top."""
        shown = np.zeros(self.map.shape, bool)
        for layer in (self.patches, self.worn):
            if layer is not None:
                shown |= (self.map == layer) & (self.map > 0)
        return shown


@dataclass(frozen=True)
class Wear:
    strength: np.ndarray  # height x width, 0 for sound paint and 1 where nothing shows through
    features: np.ndarray  # DINOv2's description of each part, to find similar clean paint


@dataclass(frozen=True)
class Analysis:
    levels: dict[str, Marks]  # one set of marks for each of LEVELS
    varnish: Varnish
    haze: Haze | None = None
    wear: Wear | None = None
    areas: np.ndarray | None = None  # which large area each pixel is on, from `find_areas`
    held_back: bool = False  # Thorough marked too much, so it shows what Careful found
    described: dict[str, np.ndarray] = field(default_factory=dict)  # for `describable` marks


@dataclass(frozen=True)
class Models:
    backbone: torch.nn.Module
    detectors: list
    speck_models: list
    varnish_models: list
    cutoffs: dict[str, dict[str, float]]  # for each of LEVELS
    haze_models: list = field(default_factory=list)
    wear_models: list = field(default_factory=list)
    trees: dict[str, Trees] = field(default_factory=dict)  # for each of LEVELS
    crack_models: list = field(default_factory=list)


@lru_cache(maxsize=1)
def load_models() -> Models:
    return Models(
        backbone=load_model(),
        detectors=load_networks("detector", DetailNet),
        speck_models=load_networks("specks", SpeckNet),
        varnish_models=load_networks("varnish", VarnishNet),
        cutoffs=json.loads((WEIGHTS_DIR / "cutoffs.json").read_text()),
        haze_models=load_networks("haze", HazeNet),
        wear_models=load_networks("wear", WearNet),
        trees={level: load_trees(WEIGHTS_DIR / "second_look.npz", level) for level in LEVELS},
        crack_models=load_networks("cracks", CrackNet),
    )


def load_networks(name: str, network) -> list:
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
    say("Checking which cracks are really there")
    cracks = find_cracks(models.crack_models, image) > AGREES if models.crack_models else None
    levels, held_back = both_levels(scores, models.cutoffs, cracks)
    if models.trees:
        say("Taking a second look at each mark")
        levels = {
            level: look_again(marks, image, scores, models.trees["careful" if held_back else level])
            for level, marks in levels.items()
        }
    spots = find_spots(image)
    levels = {level: ask_if_bare(marks, spots) for level, marks in levels.items()}
    described = {
        level: describe(image, marks.map, marks.marks, scores) for level, marks in levels.items()
    }
    haze = wear = areas = None
    if models.wear_models:
        say("Looking for worn paint")
        strength = guess_wear(models.wear_models, models.backbone, image)
        wear = Wear(strength, patch_features(models.backbone, image, LOOK))
        areas, behind = join_background(find_areas(wear.features, strength.shape))
    if models.haze_models:
        say("Looking for faded patches")
        guesses = [guess_haze(m, models.backbone, image) for m in models.haze_models]
        haze = Haze(*(np.mean(side, axis=0) for side in zip(*guesses, strict=True)))
    for level, marks in levels.items():
        if haze:
            # Wear can look a little like haze. Where wear is the stronger of the two, it wins.
            pale = (
                haze.strength if wear is None else haze.strength * (haze.strength > wear.strength)
            )
            marks = add_faded(marks, pale, models.cutoffs[level][FADED])
        if wear:
            marks = add_worn(marks, wear.strength, areas, models.cutoffs[level][WORN], behind)
        levels[level] = marks
    return Analysis(levels, varnish, haze, wear, areas, held_back, described)


def describable(marks: Marks) -> list[Mark]:
    """The marks that `describe` measures, in the same order. Faded and worn areas are not."""
    return [m for m in marks.marks if m.kind not in (FADED, WORN)]


def both_levels(
    scores: dict[str, np.ndarray],
    cutoffs: dict[str, dict[str, float]],
    cracks: np.ndarray | None = None,
) -> tuple[dict[str, Marks], bool]:
    """The marks for each level, and whether Thorough had to be held back to Careful's marks.

    A repair is copied from the paint around it. When most of a painting would be repaired, what
    comes out is no longer the painting.
    """
    levels = {level: separate_marks(scores, cutoffs[level], cracks) for level in LEVELS}
    held_back = (levels["thorough"].map > 0).mean() > MOST_MARKED
    if held_back:
        levels["thorough"] = levels["careful"]
    return levels, bool(held_back)


def look_again(
    found: Marks, image: np.ndarray, scores: dict[str, np.ndarray], trees: Trees
) -> Marks:
    """Cut away healthy paint beside thin splits, and set aside what is almost surely painted.

    Anything the app is unsure about stays a normal mark, so that damage is not left behind.
    """
    everything = found.map > 0
    doubtful = might_be_painted(trees, image, scores, everything)
    doubtful |= slanted(image, everything)
    sure = narrow(image, everything)
    count, names, stats, _ = cv2.connectedComponentsWithStats(doubtful.astype(np.uint8))
    asked = stats[:, 4] >= ASK_SMALLEST
    asked[0] = False
    where = np.where(sure & ~doubtful, found.map, 0)
    # Number the marks that are left from 1 again, and the doubtful ones after them.
    areas = np.bincount(where.ravel(), minlength=len(found.marks) + 1)
    left = [m for m in found.marks if areas[m.id]]
    new_id = np.zeros(len(found.marks) + 1, np.int32)
    new_id[[m.id for m in left]] = np.arange(len(left)) + 1
    ask_id = np.zeros(count, np.int32)
    ask_id[asked] = np.arange(asked.sum()) + len(left) + 1
    where = np.where(asked[names], ask_id[names], new_id[where])
    marks = [replace(m, id=int(new_id[m.id]), area=int(areas[m.id])) for m in left]
    before = {m.id: m.confidence for m in found.marks}
    came_from = np.zeros(count, np.int32)
    came_from[names.ravel()] = found.map.ravel()
    marks += [
        Mark(int(ask_id[n]), PAINTED, before[int(came_from[n])], (0,) * 4, int(stats[n, 4]))
        for n in np.flatnonzero(asked)
    ]
    return Marks(_with_boxes(marks, where), where)


def ask_if_bare(found: Marks, spots: Spots) -> Marks:
    """Flag the large areas of missing paint that may only have small spots missing."""
    size = found.map.size
    marks = [
        replace(m, ask=worth_asking(spots, found.map == m.id))
        if m.kind == "missing_paint" and m.area >= LARGE * size
        else m
        for m in found.marks
    ]
    return replace(found, marks=marks)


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


def add_worn(
    found: Marks,
    strength: np.ndarray,
    areas: np.ndarray,
    cutoff: float,
    behind: int | None = None,
) -> Marks:
    """Add one mark for each area of the painting with enough wear stronger than `cutoff`.

    However scattered the wear in an area is, it is one mark, so a worn background is one choice.
    `behind` is the number of the area that is the background, if that is known.
    """
    layer, marks = np.zeros(strength.shape, np.int32), []
    for area in np.unique(areas):
        here = (areas == area) & (strength >= WORN_EDGE)
        clearly = here & (strength >= cutoff)
        if clearly.mean() < WORN_SMALLEST:
            continue
        new_id = len(found.marks) + len(marks) + 1
        layer[here] = new_id
        confidence = float(np.percentile(strength[clearly], 90))
        share = here.sum() / (areas == area).sum()
        name = "the background" if area == behind else "this part of the painting"
        note = f"{share:.0%} of {name} looks worn."
        if area == behind and share >= VERY_WORN:
            note += " Suggestion: repair the whole background in one go."
        marks.append(Mark(new_id, WORN, confidence, (0, 0, 0, 0), int(here.sum()), note))
    where = np.where(found.map > 0, found.map, layer)
    return Marks(found.marks + _with_boxes(marks, layer), where, found.patches, layer)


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


def separate_marks(
    scores: dict[str, np.ndarray], cutoffs: dict[str, float], cracks: np.ndarray | None = None
) -> Marks:
    """Turn score maps into numbered marks. Where two kinds overlap, the first in KINDS wins.

    `cracks` is True where the crack model agrees. The damage model can mark a whole cracked area,
    with the belt or bridle painted there. So near a solid slab of crack marks, a faint one only
    counts if both agree.
    """
    shape = next(iter(scores.values())).shape
    where = np.zeros(shape, np.int32)
    marks = []
    for kind in KINDS:
        found = scores[kind] >= cutoffs[kind]
        if kind == "thin_lines" and cracks is not None:
            found &= cracks | (scores[kind] >= cutoffs[CLEAR_LINES]) | ~crowded(found)
        found = found.astype(np.uint8)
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
    return [replace(m, box=_box(boxes[m.id - 1])) for m in marks]


def _box(slices: tuple[slice, slice]) -> tuple[int, int, int, int]:
    rows, cols = slices
    return (cols.start, rows.start, cols.stop - cols.start, rows.stop - rows.start)

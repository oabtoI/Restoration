"""Well-kept museum paintings, which teach the detector what isn't damage.

    python -m restoration.detector.healthy --choose   # only to rebuild the list
    python -m restoration.detector.healthy            # download and prepare them, about 30 minutes

ARTeFACT only has badly damaged paintings, so a detector trained on it alone thinks that painted
highlights, shadows and edges are missing paint. These are oil paintings on canvas from The Met.
Their paint is nearly all there, so anything called missing is almost certainly a false alarm.

Many also get patches of real missing paint copied from ARTeFACT. Otherwise the detector could
cheat by learning that museum photos never have damage.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from restoration.baselines.unusualness import load_model
from restoration.detector.prepare import (
    FINE_SIDE,
    Prepared,
    prepare,
    read_parts,
    read_prepared,
    save_parts,
)
from restoration.era.dates import read_years
from restoration.labels import BACKGROUND, CLEAN, group_mask
from restoration.marking.crops import load_painting, read_crops
from restoration.splits import SPLIT_PATH
from restoration.varnish.paintings import CATALOGUE, read_group, read_groups

LIST_PATH = Path("splits/healthy_paintings.json")
FOLDER = Path("outputs/detector/healthy")
WANTED = {"train": 120, "choose": 20, "test": 50}
PATCHED_SHARE = 2 / 3  # training paintings that get patches of real damage
LOSS = 1  # ARTeFACT's class for missing paint
EDGE = 0.01  # the outermost strip is often worn, so it isn't used either way


def choose_healthy() -> dict[str, list[int]]:
    """Oil on canvas from 1650 or later, by artists who aren't in the speck test.

    The list in use was made when a date that couldn't be read still counted as 1800.
    """
    columns = ["object_id", "medium"]
    rows = pq.read_table(hf_hub_download(**CATALOGUE), columns=columns).to_pylist()
    medium = {row["object_id"]: (row["medium"] or "").lower() for row in rows}
    speck_test_artists = {crop.artist for crop in read_crops()}
    chosen = {}
    for group, wanted in WANTED.items():
        in_colour = read_group(group)
        chosen[group] = [
            row["object_id"]
            for row in read_groups()[group]
            if row["object_id"] in in_colour
            and row["artist"] not in speck_test_artists
            and all(word in medium[row["object_id"]] for word in ("oil", "canvas"))
            and (read_years(row["object_date"]) or (0, 0))[0] >= 1650
        ][:wanted]
    return chosen


def donor_fold(group: str, position: int, folds: int = 5) -> int | None:
    """Which ARTeFACT fold a painting's copied damage comes from. None means it stays clean.

    A model must never train on damage copied from its own test paintings.
    """
    if group == "train" and position % 3 >= round(3 * PATCHED_SHARE):
        return None
    return position % folds


def paste_damage(
    image: np.ndarray, donors: list[Prepared], rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Copy a few patches of real missing paint onto a picture. Also returns where they are."""
    result, marked = image.astype(np.float32), np.zeros(image.shape[:2], bool)
    donors = [d for d in donors if group_mask(d.labels, "missing_paint").any()]
    for _ in range(int(rng.integers(3, 9))):
        donor = donors[rng.integers(len(donors))]
        mask = group_mask(donor.labels, "missing_paint")
        places = np.argwhere(mask[::8, ::8])
        if not len(places):
            continue
        side = int(np.exp(rng.uniform(np.log(80), np.log(450))))
        middle = places[rng.integers(len(places))] * 8
        top, left = np.clip(middle - side // 2, 0, np.maximum(np.array(mask.shape) - side, 0))
        area = np.s_[top : top + side, left : left + side]
        patch, shape = donor.image[area], mask[area]
        turns, flip = int(rng.integers(4)), rng.random() < 0.5
        patch, shape = np.rot90(patch, turns), np.rot90(shape, turns)
        if flip:
            patch, shape = patch[:, ::-1], shape[:, ::-1]
        height, width = (min(a, b) for a, b in zip(shape.shape, marked.shape, strict=True))
        patch, shape = patch[:height, :width], shape[:height, :width]
        y = int(rng.integers(0, marked.shape[0] - height + 1))
        x = int(rng.integers(0, marked.shape[1] - width + 1))
        # A round outline, so the patch's own square edge never shows.
        yy, xx = np.mgrid[-1 : 1 : height * 1j, -1 : 1 : width * 1j]
        shape = shape & (np.hypot(yy, xx) < 0.95)
        cover = cv2.GaussianBlur(shape.astype(np.float32), (0, 0), 0.8)[..., None]
        spot = np.s_[y : y + height, x : x + width]
        light = rng.uniform(0.85, 1.15)
        result[spot] = result[spot] * (1 - cover) + patch.astype(np.float32) * light * cover
        marked[spot] |= shape
    return result.clip(0, 255).round().astype(np.uint8), marked


def prepare_healthy() -> None:
    """Prepare every painting on the list. Finished ones are skipped, so it can resume."""
    folds = json.loads(SPLIT_PATH.read_text())["folds"]
    backbone = None
    for group, ids in json.loads(LIST_PATH.read_text()).items():
        for position, number in enumerate(ids):
            fold = donor_fold(group, position, len(folds))
            versions = {"train": [fold is not None], "choose": [False], "test": [False, True]}
            for patched in versions[group]:
                folder = _folder(number, patched)
                if folder.exists():
                    continue
                backbone = backbone or load_model()
                donors = [read_prepared(i) for i in folds[fold]] if patched else []
                image, labels = well_kept(number, donors)
                if patched:  # written first, so that a finished folder always has it
                    _donors_path(number).parent.mkdir(parents=True, exist_ok=True)
                    _donors_path(number).write_text(json.dumps(folds[fold]))
                save_parts(folder, prepare(backbone, image, labels))
        print(f"{group}: {len(ids)} paintings ready", flush=True)


def well_kept(number: int, donors: list[Prepared]) -> tuple[np.ndarray, np.ndarray]:
    """A painting and its labels, with patches of damage from the donors, if there are any."""
    image = _shrink(np.asarray(load_painting(number)))
    labels = np.zeros(image.shape[:2], np.uint8)
    if donors:
        image, marked = paste_damage(image, donors, np.random.default_rng([3, number]))
        labels[marked] = LOSS
    height, width = labels.shape
    rim = max(2, round(EDGE * max(height, width)))
    inside = np.zeros_like(labels, dtype=bool)
    inside[rim : height - rim, rim : width - rim] = True
    labels[~inside & (labels == CLEAN)] = BACKGROUND
    return image, labels


def _shrink(image: np.ndarray) -> np.ndarray:
    scale = min(1.0, FINE_SIDE / max(image.shape[:2]))
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def _folder(number: int, patched: bool) -> Path:
    return FOLDER / f"{number}{'-patched' if patched else ''}"


def _donors_path(number: int) -> Path:
    return FOLDER / f"{number}-patched.donors.json"


def donors_of(number: int) -> list[str]:
    """The ARTeFACT paintings that the damage on this one may have been copied from.

    Kept with the finished painting, because the list may have changed since it was made.
    """
    path = _donors_path(number)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing, so the copied damage may come from test paintings. Delete "
            f"{FOLDER} and run python -m restoration.detector.healthy again"
        )
    return json.loads(path.read_text())


def read_healthy(number: int, patched: bool) -> Prepared:
    return read_parts(_folder(number, patched), only_missing_paint=True)


def healthy_for_training(train_folds: list[int]) -> list[Prepared]:
    """Training paintings that are clean, or whose copied damage comes from these folds."""
    folds = json.loads(SPLIT_PATH.read_text())["folds"]
    allowed = {painting for fold in train_folds for painting in folds[fold]}
    paintings = []
    for position, number in enumerate(json.loads(LIST_PATH.read_text())["train"]):
        patched = donor_fold("train", position) is not None
        if not patched or allowed.issuperset(donors_of(number)):
            paintings.append(read_healthy(number, patched))
    return paintings


def main() -> None:
    parser = argparse.ArgumentParser(description="Get well-kept paintings ready")
    parser.add_argument("--choose", action="store_true", help="rebuild the list")
    if parser.parse_args().choose:
        LIST_PATH.write_text(json.dumps(choose_healthy()) + "\n")
    prepare_healthy()


if __name__ == "__main__":
    main()

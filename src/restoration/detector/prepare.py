"""Shrink the paintings to one size and save what DINOv2 sees in them.

    python -m restoration.detector.prepare

DINOv2 is not trained, so its output never changes and only has to be computed once.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from restoration.baselines import unusualness
from restoration.baselines.unusualness import PATCH, load_model, patch_features
from restoration.data.artefact import Record, load, read_index
from restoration.device import DEVICE
from restoration.saved import check_made_from

CACHE_DIR = Path("outputs/detector/cache")
FINE_SIDE, COARSE_SIDE = 2072, 1036  # a close look for detail, and a wider one for context


@dataclass(frozen=True)
class Prepared:
    """One painting, `rows` x `cols` patches of 14 pixels."""

    image: np.ndarray  # height x width x 3, 0 to 255
    labels: np.ndarray  # height x width, ARTeFACT class numbers
    features: np.ndarray  # rows x cols x 768, half close-up and half wide
    only_missing_paint: bool = False  # True if the labels say nothing about other damage


def prepare(model, image: np.ndarray, labels: np.ndarray) -> Prepared:
    fine = patch_features(model, image, FINE_SIDE)
    rows, cols = fine.shape[:2]
    coarse = patch_features(model, image, COARSE_SIDE)
    # OpenCV resizes at most a few channels at a time this way, so go through them in groups.
    parts = np.array_split(coarse, coarse.shape[-1] // 4, axis=-1)
    wide = np.concatenate([cv2.resize(p, (cols, rows)) for p in parts], axis=-1)
    size = (cols * PATCH, rows * PATCH)
    how = cv2.INTER_AREA if size[0] < image.shape[1] else cv2.INTER_CUBIC
    return Prepared(
        image=cv2.resize(image, size, interpolation=how),
        labels=cv2.resize(labels, size, interpolation=cv2.INTER_NEAREST),
        features=np.concatenate([fine, wide], axis=-1).astype(np.float16),
    )


def prepare_all(
    records: list[Record], folder: Path = CACHE_DIR, backbone: Path | None = None
) -> None:
    """Prepare each painting once. Finished ones are skipped, so it can resume."""
    check_made_from(folder, unusualness, Path(__file__), backbone or "the original DINOv2")
    folder.mkdir(parents=True, exist_ok=True)
    todo = [r for r in records if not (folder / f"{r.id}.npz").exists()]
    model = load_model(backbone).to(DEVICE) if todo else None
    for done, record in enumerate(todo, start=1):
        ready = prepare(model, *load(record))
        partial = folder / f"{record.id}.partial.npz"
        np.savez(partial, image=ready.image, labels=ready.labels, features=ready.features)
        partial.rename(folder / f"{record.id}.npz")
        print(f"{done}/{len(todo)} paintings prepared", flush=True)
    for record in records:
        full_size_labels(record)


def full_size_labels(record: Record, folder: Path = CACHE_DIR) -> np.ndarray:
    """The labels at the painting's own size, saved once because loading them takes 6 GB."""
    path = folder / "full_size_labels" / f"{record.id}.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        _, labels = load(record)
        partial = path.with_suffix(".partial.npz")
        np.savez_compressed(partial, labels=labels)
        partial.rename(path)
    with np.load(path) as saved:
        return saved["labels"]


def read_prepared(painting: str, folder: Path = CACHE_DIR) -> Prepared:
    with np.load(folder / f"{painting}.npz") as saved:
        return Prepared(**saved)


def save_parts(folder: Path, ready: Prepared) -> None:
    """Save an artwork as separate files, which `read_parts` can open without loading."""
    partial = folder.with_name(folder.name + ".partial")
    partial.mkdir(parents=True, exist_ok=True)
    for name in ("image", "labels", "features"):
        np.save(partial / f"{name}.npy", getattr(ready, name))
    partial.rename(folder)


def read_parts(folder: Path, only_missing_paint: bool = False) -> Prepared:
    """Read from disk only as needed, because hundreds of artworks would fill the memory."""
    parts = {
        n: np.load(folder / f"{n}.npy", mmap_mode="r") for n in ("image", "labels", "features")
    }
    return Prepared(**parts, only_missing_paint=only_missing_paint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Save DINOv2 features for every painting")
    parser.parse_args()
    prepare_all([r for r in read_index() if r.is_painting])

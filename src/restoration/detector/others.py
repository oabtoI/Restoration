"""Damaged artworks that aren't paintings, such as frescoes, mosaics, photos and drawings.

    python -m restoration.detector.others   # prepare them, about 45 minutes and 14 GB of disk

ARTeFACT labels their damage in the same way, and only 29 of its paintings have cracks or
scratches, so these give the detector many more examples. They are only ever used for training.
Any that show the same artwork as a painting are left out by `restoration.splits`.
"""

import argparse
import json
from pathlib import Path

from restoration.baselines.unusualness import load_model
from restoration.data.artefact import load, read_index
from restoration.detector.prepare import Prepared, prepare, read_parts, save_parts
from restoration.splits import SPLIT_PATH

FOLDER = Path("outputs/detector/others")


def other_artworks() -> list[str]:
    return json.loads(SPLIT_PATH.read_text())["extra_training"]


def prepare_others(part: int = 0, parts: int = 1) -> None:
    """Prepare each artwork once. Finished ones are skipped, so it can resume."""
    wanted = set(other_artworks())
    records = [r for r in read_index() if r.id in wanted][part::parts]
    todo = [r for r in records if not (FOLDER / r.id).exists()]
    model = load_model() if todo else None
    for done, record in enumerate(todo, start=1):
        save_parts(FOLDER / record.id, prepare(model, *load(record)))
        print(f"{done}/{len(todo)} artworks prepared", flush=True)


def others_for_training() -> list[Prepared]:
    return [read_parts(FOLDER / i) for i in other_artworks()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Get the other artworks ready for training")
    parser.add_argument("--part", type=int, default=0, help="which share to do, counting from 0")
    parser.add_argument("--parts", type=int, default=1, help="split the work into this many")
    args = parser.parse_args()
    prepare_others(args.part, args.parts)

"""Click once on real missing paint, and compare SAM 2's outline with the hand-drawn one.

    python -m restoration.select.evaluate

Each click is in the middle of one separate piece of missing paint on an ARTeFACT painting.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from restoration.data.artefact import Record, load, read_index
from restoration.labels import GROUPS, group_mask
from restoration.select.outline import MODEL, MODELS, Outliner, load_sam, soften

RESULTS = Path("results/outline.json")
LONGEST, SHOWN = 4000, 1600  # the app shrinks photos to the first size. Outlines use the second
SMALLEST = 0.004  # skip pieces with an area under the square of this share of the longest side
SMALL = 0.0005  # small pieces cover less than this share of the painting
PIECES = 6  # from each painting: the two largest, and others at random


def choose_paintings() -> list[Record]:
    return [
        r
        for r in read_index()
        if r.is_painting
        and max(r.width, r.height) >= 1500
        and set(r.classes) & {*GROUPS["missing_paint"]}
    ]


def pieces(missing: np.ndarray) -> list[np.ndarray]:
    _, names, stats, _ = cv2.connectedComponentsWithStats(missing.astype(np.uint8))
    areas = stats[:, cv2.CC_STAT_AREA]
    big = [n for n in np.argsort(-areas) if n and areas[n] >= (SMALLEST * max(missing.shape)) ** 2]
    others = np.random.default_rng(0).permutation(big[2:])[: PIECES - 2].astype(int)
    return [names == n for n in [*big[:2], *others]]


def middle(piece: np.ndarray) -> tuple[int, int]:
    """The point furthest from the edge."""
    depth = cv2.distanceTransform(np.pad(piece, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    row, col = np.unravel_index(depth.argmax(), depth.shape)
    return int(col), int(row)


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max(1, (a | b).sum()))


def ways() -> dict[str, tuple]:
    """Each model on the whole painting, and the app's way: a close-up, and a wider edge."""
    models = {name: load_sam(name) for name in MODELS}
    whole = {name.split("hiera-")[1]: (model, False) for name, model in models.items()}
    return {**whole, "app": (models[MODEL], True)}


def shrink(picture: np.ndarray, longest: int, how: int) -> np.ndarray:
    scale = min(1, longest / max(picture.shape[:2]))
    size = (round(picture.shape[1] * scale), round(picture.shape[0] * scale))
    return cv2.resize(picture, size, interpolation=how)


def test_painting(record: Record, tested: dict[str, tuple]) -> list[dict]:
    image, labels = load(record)
    image = shrink(image, LONGEST, cv2.INTER_AREA)
    missing = group_mask(labels, "missing_paint").astype(np.uint8)
    del labels
    found = pieces(shrink(missing, SHOWN, cv2.INTER_NEAREST) > 0)
    rows = []
    for name, (model, zoom) in tested.items():
        start = time.perf_counter()
        ready = Outliner(model, image, zoom)
        reading = time.perf_counter() - start
        for piece in found:
            col, row = middle(piece)
            height, width = piece.shape
            spot = (col + 0.5) * image.shape[1] / width, (row + 0.5) * image.shape[0] / height
            start = time.perf_counter()
            masks, best = ready.outline([(*spot, True)], (width, height))
            if name == "app":
                masks = [soften(m) for m in masks]
            clicking = time.perf_counter() - start
            rows.append(
                {
                    "painting": record.id,
                    "way": name,
                    "share": round(float(piece.mean()), 6),
                    "iou": [round(overlap(m, piece), 4) for m in masks],
                    "best": best,
                    "seconds": [round(reading, 3), round(clicking, 3)],
                }
            )
    return rows


def summary(rows: list[dict]) -> dict:
    """For each way, the first outline shown and the best one that Smaller and Larger can reach."""
    result = {}
    for name in dict.fromkeys(r["way"] for r in rows):
        mine = [r for r in rows if r["way"] == name]
        small = np.array([r["share"] < SMALL for r in mine])
        first = np.array([r["iou"][r["best"]] for r in mine])
        reach = np.array([max(r["iou"]) for r in mine])
        result[name] = {
            "clicks": len(mine),
            "first": _scores(first, small),
            "best_offered": _scores(reach, small),
            "seconds_to_read": round(float(np.median([r["seconds"][0] for r in mine])), 2),
            "seconds_per_click": round(float(np.median([r["seconds"][1] for r in mine])), 2),
        }
    return result


def _scores(iou: np.ndarray, small: np.ndarray) -> dict:
    parts = {"mean_iou": iou, "mean_iou_small": iou[small], "mean_iou_large": iou[~small]}
    means = {k: round(float(v.mean()), 3) if len(v) else None for k, v in parts.items()}
    return {**means, "at_least_half": round(float((iou >= 0.5).mean()), 3)}


def save(rows: list[dict], path: Path) -> None:
    """One click on each line, so that changes are easy to read."""
    clicks = ",\n".join(json.dumps(r) for r in rows)
    path.write_text(
        f'{{"summary": {json.dumps(summary(rows), indent=2)},\n"clicks": [\n{clicks}\n]}}\n'
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Test one-click outlines on real missing paint")
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    tested = ways()
    rows = []
    for record in choose_paintings():
        rows += test_painting(record, tested)
        print(f"{record.id}: {len(rows)} outlines so far", flush=True)
    save(rows, args.out)
    print(json.dumps(summary(rows), indent=2))


if __name__ == "__main__":
    main()

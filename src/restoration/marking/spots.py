"""Pick single spots to ask about: is this a speck?

    python -m restoration.marking.spots

A simple filter finds small marks that stand out. Some are specks, and others are look-alikes such
as bits of crack, canvas weave or painted highlights. Nothing on the page hints at the answer, and
no trained detector is involved, so the test can't favour the detector we score with it.
"""

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from restoration.marking.crops import load_crop, read_crops

SPOTS_PATH = Path("splits/speck_spots.json")
ANSWERS_PATH = Path("data/speck_answers.json")
ANSWERS = ("speck", "not", "unsure")
SIZE = 320  # pixels of painting shown around a spot
DOTS, OTHERS = 3, 1  # spots from each painting: round marks, and long or uneven ones
REPEATS = 10  # asked twice, to see how steady the answers are
APART = 30  # pixels, so that the ring on the page holds one. The saved test has a few closer
FIRST_ROUND = 15  # spots to answer before someone checks them


@dataclass(frozen=True)
class Spot:
    """A mark at `spot_x`, `spot_y` of a painting, inside the square that starts at `x`, `y`."""

    id: str
    object_id: int
    title: str
    artist: str
    x: int
    y: int
    size: int
    spot_x: int
    spot_y: int


def read_spots(path: Path = SPOTS_PATH) -> tuple[list[Spot], int]:
    """Every spot in the order asked, and how many of them are open so far."""
    saved = json.loads(path.read_text(encoding="utf-8"))
    return [Spot(**s) for s in saved["spots"]], saved["open"]


def find_marks(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centres of small marks, lighter or darker than their surroundings: round ones, then others"""
    lightness = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)[..., 0]
    lightness = cv2.GaussianBlur(lightness, (0, 0), 0.8)
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    round_marks, others = [], []
    for how in (cv2.MORPH_TOPHAT, cv2.MORPH_BLACKHAT):
        contrast = cv2.morphologyEx(lightness, how, brush).astype(np.float32)
        usual = np.median(contrast)
        spread = 1.4826 * np.median(np.abs(contrast - usual)) + 1
        strong = (contrast > max(25, usual + 10 * spread)).astype(np.uint8)
        count, _, stats, centres = cv2.connectedComponentsWithStats(strong)
        for i in range(1, count):
            width, height, area = stats[i, 2:5]
            if not 6 <= area <= 400:
                continue
            is_round = max(width, height) <= 1.6 * min(width, height) + 1
            (round_marks if is_round else others).append(centres[i])
    return tuple(np.array(m, dtype=float).reshape(-1, 2) for m in (round_marks, others))


def build_spots(seed: int = 0) -> list[Spot]:
    """Spots from every painting in a mixed order, then a few repeats spread through the end."""
    rng = np.random.default_rng(seed)
    spots = []
    areas = read_crops()
    for painting in dict.fromkeys(a.object_id for a in areas):
        found: list[list[tuple]] = [[], []]
        for area in (a for a in areas if a.object_id == painting):
            for kind, marks in zip(found, find_marks(np.asarray(load_crop(area))), strict=True):
                # Far enough from the edge that the square around it fits inside the area.
                inside = ((marks > SIZE // 2) & (marks < area.size - SIZE // 2)).all(axis=1)
                kind += [(area, round(x), round(y)) for x, y in marks[inside]]
        for kind, wanted in zip(found, (DOTS, OTHERS), strict=True):
            left = wanted
            for n in rng.permutation(len(kind)):
                area, x, y = kind[n]
                x, y = area.x + x, area.y + y
                mine = [s for s in spots if s.object_id == painting]
                if any(np.hypot(s.spot_x - x, s.spot_y - y) < APART for s in mine):
                    continue
                spots.append(
                    Spot(
                        id=f"{painting}-{sum(s.object_id == painting for s in spots) + 1}",
                        object_id=painting,
                        title=area.title,
                        artist=area.artist,
                        x=x - SIZE // 2,
                        y=y - SIZE // 2,
                        size=SIZE,
                        spot_x=x,
                        spot_y=y,
                    )
                )
                left -= 1
                if not left:
                    break
    spots = [spots[n] for n in rng.permutation(len(spots))]
    first_half = spots[: len(spots) // 2]
    for n in rng.permutation(len(first_half))[:REPEATS]:
        again = Spot(**{**asdict(first_half[n]), "id": f"{first_half[n].id}-again"})
        spots.insert(int(rng.integers(len(spots) * 3 // 4, len(spots) + 1)), again)
    return spots


def read_answers() -> dict[str, str]:
    return json.loads(ANSWERS_PATH.read_text()) if ANSWERS_PATH.exists() else {}


def save_answer(spot: Spot, answer: str) -> None:
    if answer not in ANSWERS:
        raise ValueError(f"the answer must be one of {', '.join(ANSWERS)}")
    answers = {**read_answers(), spot.id: answer}
    ANSWERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = ANSWERS_PATH.with_suffix(".tmp")
    temporary.write_text(json.dumps(answers, indent=1) + "\n")
    os.replace(temporary, ANSWERS_PATH)


if __name__ == "__main__":
    if SPOTS_PATH.exists():
        # New marks could get the numbers of old ones, and with those the old answers.
        raise SystemExit(f"{SPOTS_PATH} exists already, and {ANSWERS_PATH} belongs to it")
    chosen = [asdict(s) for s in build_spots()]
    text = json.dumps({"open": FIRST_ROUND, "spots": chosen}, indent=1, ensure_ascii=False)
    SPOTS_PATH.write_text(text + "\n", encoding="utf-8")
    print(f"Saved {len(chosen)} spots")

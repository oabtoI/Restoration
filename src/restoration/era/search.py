"""Find undamaged paintings that look like one painting, and come from the same time.

    python -m restoration.era.search --group choose   # to pick between the models
    python -m restoration.era.search --group test     # only for the final score

This checks whether a search by looks alone finds paintings from the right time. It doesn't train
anything. The library is the `train` group of `splits/varnish_paintings.json`. Every artist is in
one group only, so a painting can't be dated by another work of the same artist.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from restoration.era.dates import middle, read_years, years_apart
from restoration.era.looks import LOOKS
from restoration.saved import whole_file
from restoration.varnish.paintings import IMAGES_DIR, is_colour_photo, read_groups

CLOSE = 25  # paintings at most this many years apart count as from the same time
NEAREST = 10
OUT = Path("outputs/era")
TESTING = Path("splits/real_damage.json")


def real_damage_ids() -> set[int]:
    """The Met's numbers for the real damaged paintings, which must stay out of the library."""
    pages = [p["page"] for p in json.loads(TESTING.read_text(encoding="utf-8"))["paintings"]]
    return {int(page.rsplit("/", 1)[1]) for page in pages if "metmuseum.org" in page}


def dated(group: str) -> list[dict]:
    """The downloaded colour photos of a group whose date can be read."""
    kept, hidden = [], real_damage_ids()
    for row in read_groups()[group]:
        path, years = IMAGES_DIR / f"{row['object_id']}.png", read_years(row["object_date"])
        if years is None or row["object_id"] in hidden or not path.exists():
            continue
        if is_colour_photo(np.asarray(Image.open(path))):
            kept.append({**row, "years": years})
    return kept


def describe(rows: list[dict], look: str) -> np.ndarray:
    """One line of numbers for each painting. Kept on disk, because it takes a while."""
    lines = []
    for row in rows:
        path = OUT / look / f"{row['object_id']}.npy"
        if not path.exists():
            image = np.asarray(Image.open(IMAGES_DIR / f"{row['object_id']}.png").convert("RGB"))
            with whole_file(path) as file:
                np.save(file, LOOKS[look](image))
        lines.append(np.load(path))
    return np.stack(lines)


def find(
    wanted: np.ndarray,
    library: np.ndarray,
    years: list[tuple[int, int]] | None = None,
    time: tuple[int, int] | None = None,
    close: int = CLOSE,
) -> np.ndarray:
    """The places in the library, from most to least alike. With `time`, only from that time."""
    order = np.argsort(-(library @ wanted), kind="stable")
    if time is None:
        return order
    return order[[years_apart(years[n], time) <= close for n in order]]


def guess_year(wanted: np.ndarray, library: np.ndarray, years: list, count: int = NEAREST) -> float:
    """The middle of the dates of the paintings that look most alike."""
    return float(np.median([middle(years[n]) for n in find(wanted, library)[:count]]))


def score(
    wanted: np.ndarray, library: np.ndarray, real: list, years: list, count: int = NEAREST
) -> dict[str, float]:
    """How often the nearest paintings are from the right time, beside picking at random."""
    same = np.array([[years_apart(a, b) <= CLOSE for b in years] for a in real])
    nearest = np.array([find(line, library)[:count] for line in wanted])
    found = np.take_along_axis(same, nearest, axis=1).mean(axis=1)
    off = [
        abs(guess_year(line, library, years, count) - middle(a))
        for line, a in zip(wanted, real, strict=True)
    ]
    always = np.median([middle(y) for y in years])
    resampled = np.random.default_rng(0).integers(0, len(found), (2000, len(found)))
    low, high = np.quantile(found[resampled].mean(axis=1), (0.025, 0.975))
    return {
        "paintings": len(real),
        "library": len(years),
        "right_time": round(float(found.mean()), 3),
        "right_time_low": round(float(low), 3),
        "right_time_high": round(float(high), 3),
        "right_time_at_random": round(float(same.mean()), 3),
        "years_off": round(float(np.median(off)), 1),
        "years_off_always_guessing_the_middle": round(
            float(np.median([abs(always - middle(a)) for a in real])), 1
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the search for paintings of one time")
    parser.add_argument("--group", choices=("choose", "test"), default="choose")
    parser.add_argument("--looks", nargs="*", choices=tuple(LOOKS), default=list(LOOKS))
    parser.add_argument("--limit", type=int, help="only this many library paintings, to try it")
    given = parser.parse_args()
    library, asked = dated("train")[: given.limit], dated(given.group)[: given.limit]
    results = {}
    for look in given.looks:
        results[look] = score(
            describe(asked, look),
            describe(library, look),
            [row["years"] for row in asked],
            [row["years"] for row in library],
        )
        print(look, json.dumps(results[look]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if given.limit is None:
        (OUT / f"{given.group}.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()

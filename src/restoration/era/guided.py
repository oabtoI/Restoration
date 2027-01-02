"""Does a painting from the same time help the painting model fill a hole?

    python -m restoration.era.guided --plan          # choose the holes and the references
    python -m restoration.era.guided --paint FOLDER  # needs a GPU, such as a free one on Kaggle
    python -m restoration.era.guided --score FOLDER  # compare the fills with the real paint

Hides a part of 20 undamaged Met paintings, and fills each hole in five ways:
- `plain`: as the app does now, with no help
- `words`: the sentence also says when the painting was made
- `same_time`: also shown a random painting from the same time
- `alike`: also shown the painting that looks most alike, from any time
- `both`: also shown the painting that looks most alike among those from the same time

If `both` isn't better than `plain`, showing another painting isn't worth building.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from restoration.era.dates import middle, years_apart
from restoration.marking.crops import load_painting
from restoration.repair.evaluate import roughness
from restoration.repair.fill import fill
from restoration.saved import whole_file
from restoration.style.choose import find_faces
from restoration.style.holes import SENTENCE, fill_holes
from restoration.style.rebuild import MATCH, REFERENCE_SIDE
from restoration.varnish.colour import delta_e, to_lab
from restoration.varnish.paintings import EDGE

PLAN_PATH = Path("splits/era_fills.json")
WAYS = ("plain", "words", "same_time", "alike", "both")
SEEDS = (0, 1, 2)
SIDE = 768  # of the square that is painted
HOLE = 0.16  # radius of a hole, as a share of that square
CLOSE = 25  # years
# Chosen by eye from the `test` group: undamaged, from 1340 to 1890, and of mixed subjects.
PAINTINGS = (459132, 458982, 436894, 436722, 435914, 438139, 436817, 437745, 437374, 441230)
PAINTINGS += (437506, 436846, 12975, 437954, 11611, 11651, 12644, 10491, 439844, 10239)


def without_edge(photo: np.ndarray) -> np.ndarray:
    """The same cut that `varnish.paintings` makes, so that places agree."""
    down, across = (round(n * EDGE) for n in photo.shape[:2])
    return photo[down : photo.shape[0] - down, across : photo.shape[1] - across]


def choose_square(image: np.ndarray) -> list[float]:
    """Top, left and side of a square to work on, as shares of the longest side.

    The hole goes in its middle: on the largest face, or else on the most detailed spot.
    """
    height, width = image.shape[:2]
    longest, shortest = max(height, width), min(height, width)
    faces = find_faces(image)
    if faces:
        left, top, wide, tall = max((box for box, _ in faces), key=lambda box: box[2] * box[3])
        side = np.clip(2 * max(wide, tall), 0.3 * longest, shortest)
        y, x = top + 0.6 * tall, left + 0.5 * wide
    else:
        side = min(0.5 * longest, shortest)
        detail = cv2.GaussianBlur(roughness(image).astype(np.float32), (0, 0), HOLE * side)
        room = int(side / 2)
        inside = detail[room : height - room + 1, room : width - room + 1]
        y, x = (n + room for n in np.unravel_index(inside.argmax(), inside.shape))
    top, left = np.clip(y - side / 2, 0, height - side), np.clip(x - side / 2, 0, width - side)
    return [round(float(n / longest), 4) for n in (top, left, side)]


def hole(seed: int, side: int = SIDE) -> np.ndarray:
    """An uneven hole in the middle of the square, like flaked paint."""
    rng = np.random.default_rng(seed)
    angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    edge = np.ones(len(angles))
    for waves in range(2, 9):
        edge += rng.normal(0, 0.28 / waves) * np.cos(waves * angles + rng.uniform(0, 2 * np.pi))
    edge = edge.clip(0.6, 1.5) * HOLE * side
    corners = np.stack([side / 2 + edge * np.cos(angles), side / 2 + edge * np.sin(angles)], axis=1)
    mask = np.zeros((side, side), np.uint8)
    cv2.fillPoly(mask, [corners.round().astype(np.int32)], 1)
    return mask > 0


def cut(photo: np.ndarray, square: list[float], side: int = SIDE) -> np.ndarray:
    top, left, size = (round(n * max(photo.shape[:2])) for n in square)
    part = photo[top : top + size, left : left + size]
    way = cv2.INTER_AREA if size > side else cv2.INTER_CUBIC
    return cv2.resize(part, (side, side), interpolation=way)


def make_plan(look: str) -> dict:
    """Search with the hole in place, as the app would have to, and never with the real paint."""
    from restoration.era.looks import LOOKS
    from restoration.era.search import IMAGES_DIR, dated, describe, find

    library = dated("train")
    lines, years = describe(library, look), [row["years"] for row in library]
    rng, rows = np.random.default_rng(0), {row["object_id"]: row for row in dated("test")}
    plan = []
    for number in PAINTINGS:
        row = rows[number]
        image = np.asarray(Image.open(IMAGES_DIR / f"{number}.png").convert("RGB"))
        square = choose_square(image)
        top, left, side = (round(n * max(image.shape[:2])) for n in square)
        lost = np.zeros(image.shape[:2], bool)
        part = lost[top : top + side, left : left + side]
        small = cv2.resize(hole(number).astype(np.uint8), part.shape[::-1], interpolation=0)
        part[:] = small > 0
        wanted = LOOKS[look](fill(image, lost))
        near = find(wanted, lines, years, row["years"], CLOSE)
        if not len(near):
            raise ValueError(f"no painting in the library is from the time of {number}")
        picked = {
            "same_time": int(rng.choice(near)),
            "alike": int(find(wanted, lines)[0]),
            "both": int(near[0]),
        }
        plan.append(
            {
                "object_id": number,
                "title": row["title"],
                "artist": row["artist"],
                "years": row["years"],
                "square": square,
                "references": {way: library[n]["object_id"] for way, n in picked.items()},
                "reference_years": {way: library[n]["years"] for way, n in picked.items()},
            }
        )
    return {
        "note": "Testing only. Holes are made up, and the real paint under them is known.",
        "look": look,
        "paintings": plan,
    }


def reference(number: int) -> np.ndarray:
    """The middle of another painting."""
    from restoration.era.looks import middle_square

    return middle_square(without_edge(np.asarray(load_painting(number))), REFERENCE_SIDE)


def sentence(way: str, years: list[int]) -> str:
    if way == "words":
        return f"{SENTENCE} It was painted around {round(middle(tuple(years)) / 10) * 10}."
    return SENTENCE if way == "plain" else SENTENCE + MATCH


def same_as(way: str, entry: dict) -> str:
    """The first way that is shown the same painting as this one."""
    shown = entry["references"]
    return next(w for w in WAYS if w == way or (way in shown and shown.get(w) == shown[way]))


def paint_all(folder: Path, painter, plan: dict, shard=0, shards=1, minutes=1e9, limit=None):
    """Paint every hole, a whole painting at a time. It can be resumed."""
    folder.mkdir(parents=True, exist_ok=True)
    end = time.time() + 60 * minutes
    for entry in plan["paintings"][:limit][shard::shards]:
        number = entry["object_id"]
        real = cut(without_edge(np.asarray(load_painting(number))), entry["square"])
        lost = hole(number)
        first = fill(real, lost)
        for name, picture in (("real", real), ("lama", first)):
            Image.fromarray(picture).save(folder / f"{number}-{name}.png")
        for way in WAYS:
            shown = None
            if way in entry["references"]:
                shown = reference(entry["references"][way])
                Image.fromarray(shown).save(folder / f"{number}-{way}-reference.jpg", quality=90)
            for seed in SEEDS:
                path = folder / f"{number}-{way}-{seed}.png"
                if path.exists():
                    continue
                # Two ways often pick the same painting, and would paint the same fill.
                twin = folder / f"{number}-{same_as(way, entry)}-{seed}.png"
                if twin.exists():
                    with whole_file(path) as file:
                        file.write(twin.read_bytes())
                    continue
                if time.time() > end:
                    print("Out of time, stopping here", flush=True)
                    return
                started = time.time()

                def help_with(picture, mask, words, _, start, shown=shown):
                    return painter(picture, mask, words, shown, start)

                words = sentence(way, entry["years"])
                everything = np.s_[:SIDE, :SIDE]
                done = fill_holes(
                    real, lost, first, help_with, sentence=words, seed=seed, view=everything
                )
                with whole_file(path) as file:
                    Image.fromarray(done.picture).save(file, "PNG")
                print(path.name, round(time.time() - started), "s", flush=True)


def score_fill(filled: np.ndarray, real: np.ndarray, lost: np.ndarray, describe) -> dict:
    """Lower is better for the first two. Texture is best at 1."""
    soft = [to_lab(cv2.GaussianBlur(p, (0, 0), 4)) for p in (filled, real)]
    new, old = describe(filled), describe(real)
    share = cv2.resize(lost.astype(np.float32), new.shape[1::-1], interpolation=cv2.INTER_AREA)
    return {
        "colour_error": float(delta_e(soft[0][lost], soft[1][lost]).mean()),
        "looks_different": float((1 - (new * old).sum(axis=-1))[share > 0.5].mean()),
        "texture": float(roughness(filled)[lost].mean() / roughness(real)[lost].mean()),
    }


def score_all(folder: Path, plan: dict, describe) -> dict:
    """Only paintings with every way and every start count, so that the ways are compared fairly."""
    scores = {way: [] for way in ("lama", *WAYS)}
    used = []
    for entry in plan["paintings"]:
        number = entry["object_id"]
        names = {way: [f"{number}-{way}-{seed}.png" for seed in SEEDS] for way in WAYS}
        names["lama"] = [f"{number}-lama.png"]
        if not all((folder / n).exists() for each in names.values() for n in each):
            continue
        used.append(number)
        real, lost = np.asarray(Image.open(folder / f"{number}-real.png")), hole(number)
        for way, files in names.items():
            each = [
                score_fill(np.asarray(Image.open(folder / n)), real, lost, describe) for n in files
            ]
            scores[way].append([list(s.values()) for s in each] * (1 if way != "lama" else 3))
    if not used:
        raise ValueError(f"{folder} holds no painting that is finished in every way")
    return {"paintings": used, "ways": summarise({w: np.array(s) for w, s in scores.items()})}


def summarise(scores: dict[str, np.ndarray]) -> dict:
    """`scores` holds paintings x starts x measures. Every way is compared with `plain`."""
    rng, results = np.random.default_rng(0), {}
    for way, each in scores.items():
        results[way] = {}
        for n, measure in enumerate(("colour_error", "looks_different", "texture")):
            values = each[..., n]
            found = {"mean": values.mean(), "each_start": values.mean(axis=0).tolist()}
            if way != "plain" and measure != "texture":
                apart = values.mean(axis=1) - scores["plain"][..., n].mean(axis=1)
                picks = rng.integers(0, len(apart), (5000, len(apart)))
                low, high = np.quantile(apart[picks].mean(axis=1), (0.025, 0.975))
                found |= {"against_plain": apart.mean(), "low": low, "high": high}
                found["paintings_better"] = int((apart < 0).sum())
            results[way][measure] = {
                k: [round(float(x), 4) for x in v] if isinstance(v, list) else round(float(v), 4)
                for k, v in found.items()
            }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Test whether paintings of one time help a fill")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--look", default="csd", help="how --plan searches: dino or csd")
    parser.add_argument("--paint", type=Path)
    parser.add_argument("--score", type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--minutes", type=float, default=1e9)
    parser.add_argument("--limit", type=int, help="only the first few paintings, to try it")
    given = parser.parse_args()
    if given.plan:
        plan = make_plan(given.look)
        PLAN_PATH.write_text(json.dumps(plan, indent=1, ensure_ascii=False) + "\n")
        same = sum(
            years_apart(p["years"], p["reference_years"]["alike"]) <= CLOSE
            for p in plan["paintings"]
        )
        print(f"Saved {PLAN_PATH}. `alike` is from the same time in {same} of {len(PAINTINGS)}.")
    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    if given.paint:
        from restoration.style.painter import paint_unseen, read_ahead

        mine = plan["paintings"][: given.limit][given.shard :: given.shards]
        read_ahead(sentence(way, entry["years"]) for entry in mine for way in WAYS)
        paint_all(
            given.paint, paint_unseen, plan, given.shard, given.shards, given.minutes, given.limit
        )
    if given.score:
        from restoration.baselines.unusualness import load_model, patch_features

        model = load_model()
        results = score_all(given.score, plan, lambda image: patch_features(model, image, SIDE))
        (given.score / "scores.json").write_text(json.dumps(results, indent=1) + "\n")
        for way, found in results["ways"].items():
            print(way, {k: v["mean"] for k, v in found.items()}, flush=True)


if __name__ == "__main__":
    main()

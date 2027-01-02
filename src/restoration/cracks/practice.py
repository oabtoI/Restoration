"""Make practice pictures that teach a small model to tell cracks from painted strokes.

    python -m restoration.cracks.practice photos           # undamaged Met paintings, 1600 pixels
    python -m restoration.cracks.practice make --count 40000

Each picture is a piece of an undamaged painting. Thin strokes and cracks are drawn on it in the
same colours and widths, so colour or width alone can't tell them apart. Only shape can.
"""

import argparse
import json
import ssl
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import certifi
import cv2
import numpy as np
from scipy.spatial import cKDTree

from restoration.marking.crops import IMAGE_URL
from restoration.varnish.paintings import EDGE

WORK_DIR = Path("outputs/cracks")
SIDE = 192
LONGEST = 1600  # pixels of each downloaded painting
CRACK, STROKE, UNSURE = 1, 2, 3  # unsure: real brushwork that stands out, which nobody labelled
GROUPS = ("train", "choose")  # no artist is in both
FINER = 4  # lines are drawn this many times larger, then shrunk, so they have soft edges
SEEN = 7  # grey levels: a line that changes the picture less than this is not in the answers
PHOTOS: dict[str, list[np.ndarray]] = {}


def download(folder: Path = WORK_DIR) -> int:
    """Get the paintings, but never one of the 20 that the app is tested on."""
    tested = json.loads(Path("splits/real_damage.json").read_text(encoding="utf-8"))["paintings"]
    hidden = {p["page"].rsplit("/", 1)[1] for p in tested}
    rows = json.loads(Path("splits/varnish_paintings.json").read_text(encoding="utf-8"))
    security = ssl.create_default_context()
    security.load_verify_locations(certifi.where())
    jobs = [
        (number, folder / group / f"{number}.jpg")
        for group in GROUPS
        for number in (row["object_id"] for row in rows[group])
        if str(number) not in hidden
    ]
    with ThreadPoolExecutor(8) as pool:
        return sum(pool.map(partial(_save, security), *zip(*jobs, strict=True)))


def _save(security: ssl.SSLContext, number: int, path: Path) -> bool:
    if path.exists():
        return True
    for _ in range(3):
        try:
            url = IMAGE_URL.format(object_id=number)
            with urllib.request.urlopen(url, timeout=60, context=security) as response:
                image = cv2.imdecode(np.frombuffer(response.read(), np.uint8), cv2.IMREAD_COLOR)
        except urllib.error.HTTPError as problem:
            if problem.code == 404:
                return False
        except OSError:
            pass
        else:
            height, width = image.shape[:2]
            down, across = round(height * EDGE), round(width * EDGE)
            image = image[down : height - down, across : width - across]
            scale = min(1, LONGEST / max(image.shape[:2]))
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            path.parent.mkdir(parents=True, exist_ok=True)
            return cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return False


def crackle(rng: np.random.Generator) -> np.ndarray:
    """The borders between bent cells, in one or two sizes, broken in places."""
    drawn = np.zeros((SIDE, SIDE), np.float32)
    down, across = np.mgrid[:SIDE, :SIDE].astype(np.float32)
    for _ in range(rng.integers(1, 3)):
        cell, stretch = rng.uniform(7, 45), np.exp(rng.normal(0, 0.5))
        wide, high = cell * np.sqrt(stretch), cell / np.sqrt(stretch)
        columns, rows = np.meshgrid(
            np.arange(-wide, SIDE + 2 * wide, wide), np.arange(-high, SIDE + 2 * high, high)
        )
        uneven = rng.uniform(0.2, 0.6)
        columns = columns + rng.normal(0, uneven, columns.shape) * wide
        rows = rows + rng.normal(0, uneven, rows.shape) * high
        bend = rng.uniform(0, 2)
        x, y = across + _waves(rng, 6, bend), down + _waves(rng, 6, bend)
        centres = cKDTree(np.stack([columns.ravel(), rows.ravel()], 1))
        far, _ = centres.query(np.stack([x.ravel(), y.ravel()], 1), k=2)
        gap = ((far[:, 1] - far[:, 0]) / 2).reshape(SIDE, SIDE).astype(np.float32)
        slope = cv2.magnitude(cv2.Sobel(gap, -1, 1, 0) / 8, cv2.Sobel(gap, -1, 0, 1) / 8)
        width = np.exp(rng.uniform(np.log(0.12), np.log(1.2))) * np.exp(_waves(rng, 16, 0.35))
        line = (1 - (gap / np.maximum(slope, 0.35) - width) / 0.7).clip(0, 1)
        line *= _waves(rng, 11, 1) > rng.uniform(-2.5, -0.3)
        drawn = np.maximum(drawn, line * rng.uniform(0.6, 1))
    return drawn * (_waves(rng, 40, 1) > rng.uniform(-3, 0))


def split(rng: np.random.Generator) -> np.ndarray:
    """One long crack in wood or canvas: jagged, of uneven width, with short side cracks."""
    points = 60
    angle = rng.choice([0, np.pi / 2]) + rng.normal(0, 0.12)
    along = np.array([np.cos(angle), np.sin(angle)])
    aside = np.array([-np.sin(angle), np.cos(angle)])
    wander = np.cumsum(rng.normal(0, rng.uniform(0.3, 1.3), points)) + rng.normal(0, 0.5, points)
    place = np.linspace(-0.5, 0.5, points)[:, None] * rng.uniform(0.4, 1.6) * SIDE
    line = rng.uniform(0.15 * SIDE, 0.85 * SIDE, 2) + place * along + wander[:, None] * aside
    uneven = cv2.GaussianBlur(rng.normal(0, 0.6, (1, points)), (0, 0), 1.5)[0]
    paths = [(line, np.exp(rng.uniform(np.log(0.8), np.log(5))) * np.exp(uneven))]
    for _ in range(rng.integers(0, 8)):
        out = np.sign(rng.normal()) * aside * rng.uniform(0.5, 3)
        side = np.cumsum(rng.normal(0, 0.5, (8, 1)) * along + out, 0)
        paths.append((line[rng.integers(points)] + side, np.full(8, rng.uniform(0.6, 1.5))))
    return _draw(paths)


def stroke(rng: np.random.Generator) -> np.ndarray:
    """Lines that an artist could have painted: smooth, often long, often in groups."""
    angle, length = rng.uniform(0, np.pi), rng.uniform(0.12, 1.6) * SIDE
    bend = rng.choice([0, rng.normal(0, 1.2)])
    gap, fan = rng.uniform(4, 18), rng.choice([0, 0, rng.uniform(-0.2, 0.2)])
    width, start = np.exp(rng.uniform(np.log(0.8), np.log(6))), rng.uniform(0, SIDE, 2)
    place = np.linspace(-0.5, 0.5, 40)
    widths = width * (0.6 - 0.8 * place if rng.random() < 0.4 else np.ones(40))
    paths = []
    for n in range(rng.choice([1, 1, 2, 4, 8])):
        turn = angle + n * fan + bend * place
        steps = np.stack([np.cos(turn), np.sin(turn)], 1) * length / 40
        beside = np.array([-np.sin(angle), np.cos(angle)]) * gap * n
        paths.append((start + beside + np.cumsum(steps, 0) - steps.sum(0) / 2, widths))
    return _draw(paths)


def practice_picture(
    rng: np.random.Generator, paintings: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """A picture, and the answer for each pixel: 0, CRACK, STROKE or UNSURE."""
    image = paintings[rng.integers(len(paintings))]
    height, width = image.shape[:2]
    size = min(height, width, int(SIDE * np.exp(rng.uniform(np.log(0.5), np.log(2.5)))))
    top, left = rng.integers(0, height - size + 1), rng.integers(0, width - size + 1)
    how = cv2.INTER_CUBIC if size < SIDE else cv2.INTER_AREA
    piece = image[top : top + size, left : left + size]
    picture = cv2.resize(piece, (SIDE, SIDE), interpolation=how)
    answer = np.where(_brushwork(picture), UNSURE, 0).astype(np.uint8)
    picture = picture.astype(np.float32)
    if rng.random() < 0.75:
        for _ in range(rng.integers(1, 5)):
            line = stroke(rng) * rng.uniform(0.4, 1)
            picture = _lay(picture, line, _colour(picture, rng), answer, STROKE)
    which = rng.random()  # crackle, both, splits, or no crack at all
    layers = [crackle(rng)] if which < 0.65 else []
    if 0.5 < which < 0.85:
        layers += [split(rng) for _ in range(rng.integers(1, 3))]
    for layer in layers:
        line = layer * rng.uniform(0.35, 0.95)
        picture = _lay(picture, line, _colour(picture, rng), answer, CRACK)
    picture = cv2.GaussianBlur(picture, (0, 0), rng.uniform(0.3, 0.9))
    picture += rng.normal(0, rng.uniform(0, 5), picture.shape)
    picture = picture.clip(0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        quality = [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(55, 95))]
        picture = cv2.imdecode(cv2.imencode(".jpg", picture, quality)[1], cv2.IMREAD_COLOR)
    return picture, answer


def make(count: int, folder: Path = WORK_DIR, workers: int = 4) -> None:
    for group, number in zip(GROUPS, (count, max(64, count // 30)), strict=True):
        photos = (cv2.imread(str(path)) for path in sorted((folder / group).glob("*.jpg")))
        PHOTOS[group] = [p for p in photos if min(p.shape[:2]) > 100]
        for name, shape in (("x", (number, SIDE, SIDE, 3)), ("y", (number, SIDE, SIDE))):
            np.lib.format.open_memmap(folder / f"{group}-{name}.npy", "w+", np.uint8, shape)
        starts = range(0, number, 64)
        with Pool(workers) as pool:  # forked, so the paintings are in memory only once
            pool.starmap(_fill, [(folder, group, n, min(64, number - n)) for n in starts], 1)
        print(group, number, flush=True)


def _fill(folder: Path, group: str, start: int, count: int) -> None:
    cv2.setNumThreads(1)
    pictures, answers = (
        np.lib.format.open_memmap(folder / f"{group}-{name}.npy", "r+") for name in "xy"
    )
    for n in range(start, start + count):
        rng = np.random.default_rng([GROUPS.index(group), n])
        pictures[n], answers[n] = practice_picture(rng, PHOTOS[group])


def _waves(rng: np.random.Generator, size: float, strength: float) -> np.ndarray:
    few = max(4, round(SIDE / size) + 3)
    noise = rng.normal(size=(few, few)).astype(np.float32)
    return cv2.resize(noise, (SIDE, SIDE), interpolation=cv2.INTER_CUBIC) * strength


def _draw(paths: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    drawn = np.zeros((SIDE * FINER, SIDE * FINER), np.uint8)
    for points, widths in paths:
        corners = [tuple(map(int, p)) for p in np.round(points * FINER)]
        for a, b, width in zip(corners[:-1], corners[1:], widths[:-1], strict=True):
            cv2.line(drawn, a, b, 255, max(1, round(float(width) * FINER)), cv2.LINE_AA)
    return cv2.resize(drawn, (SIDE, SIDE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def _brushwork(picture: np.ndarray) -> np.ndarray:
    grey = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    dark = cv2.morphologyEx(grey, cv2.MORPH_BLACKHAT, disc)
    return np.maximum(dark, cv2.morphologyEx(grey, cv2.MORPH_TOPHAT, disc)) > 10


def _colour(picture: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Dark, light, a colour from the painting, or any colour. Blue, green, red."""
    which = rng.random()
    if which < 0.45:
        return rng.uniform(5, 90) * np.array([0.75, 0.9, 1])
    if which < 0.7:
        return rng.uniform(150, 240) * np.array([0.8, 0.93, 1])
    if which < 0.85:
        return picture[rng.integers(SIDE), rng.integers(SIDE)]
    return rng.uniform(20, 230, 3)


def _lay(
    picture: np.ndarray, line: np.ndarray, colour: np.ndarray, answer: np.ndarray, kind: int
) -> np.ndarray:
    """Draw a line on the picture, and write it in the answers where it can be seen."""
    after = picture * (1 - line[..., None]) + colour * line[..., None]
    answer[(line > 0.3 * line.max()) & (np.abs(after - picture).mean(-1) > SEEN)] = kind
    return after


def main() -> None:
    parser = argparse.ArgumentParser(description="Make practice pictures of cracks and strokes")
    parser.add_argument("step", choices=("photos", "make"))
    parser.add_argument("--count", type=int, default=40000)
    args = parser.parse_args()
    if args.step == "photos":
        print(download(), "paintings")
    else:
        make(args.count)


if __name__ == "__main__":
    main()

"""Paint a few versions of a lost part, such as hair or a jaw, on another computer.

    python -m restoration.style.versions job outputs/hair-versions.zip

The painting model needs a large GPU, so the app doesn't run it. The app saves a `Job`: the part of
the photo around the hair, and what a person marked on it. This file paints the job, on Kaggle for
example, and saves everything in one zip. The app opens that and fits each version into the photo.
"""

import argparse
import io
import json
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from restoration.style.finish import finish
from restoration.style.hairline import HAIRLINE, fade_in
from restoration.style.holes import SENTENCE, join
from restoration.style.rebuild import HAIR, MULTIPLE, Painter, _resize, window

SIDE = 768  # the largest picture that a free Kaggle GPU has the memory to paint
MOST = 6  # versions in one job
BIGGEST = 300_000_000  # bytes, once a file of versions is unpacked
MASKS = ("hair", "hairline", "healthy", "outline")
HAIR_KIND, PART_KIND = "hair", "part"


@dataclass(frozen=True)
class Job:
    """What the painting model needs, and what the app needs to put its answer back."""

    fingerprint: str  # of the photo's file, so that versions can't land on the wrong one
    size: tuple[int, int]  # width and height of the photo
    corner: tuple[int, int]  # left and top of the part that is painted
    look: str  # the hair in a few words
    count: int
    picture: np.ndarray  # the part, at the size it is painted
    healthy: np.ndarray  # True on good paint, at that size too
    hair: np.ndarray  # True where the hair or other part is rebuilt, at full size
    hairline: np.ndarray  # True on the strip where hair and skin are blended, at full size
    outline: np.ndarray  # True inside what a person marked, at full size. For hair, the hair
    kind: str = HAIR_KIND

    @property
    def view(self) -> tuple[slice, slice]:
        (left, top), (height, width) = self.corner, self.hair.shape
        return slice(top, top + height), slice(left, left + width)

    def files(self) -> dict[str, bytes]:
        words = {
            n: getattr(self, n) for n in ("fingerprint", "size", "corner", "look", "count", "kind")
        }
        found = {"job.json": json.dumps(words).encode(), "picture.jpg": _jpeg(self.picture)}
        return found | {f"{name}.png": _png(getattr(self, name)) for name in MASKS}


def make_job(
    photo: np.ndarray,
    hair: np.ndarray,
    hairline: np.ndarray,
    healthy: np.ndarray,
    look: str,
    count: int,
    fingerprint: str,
) -> Job:
    if not hair.any():
        raise ValueError("no hair is marked")
    view = window(hair | hairline, MULTIPLE)
    picture, good = _resize(photo[view], (healthy & ~hair & ~hairline)[view], SIDE)
    height, width = photo.shape[:2]
    corner = view[1].start, view[0].start
    size = (width, height)
    strip = hairline[view]
    return Job(fingerprint, size, corner, look, count, picture, good, hair[view], strip, hair[view])


def make_part_job(
    photo: np.ndarray,
    lost: np.ndarray,
    outline: np.ndarray,
    look: str,
    count: int,
    fingerprint: str,
) -> Job:
    """A job for anything but hair. `photo` is already repaired, and only `lost` is repainted.

    `outline` is what a person marked as one thing. Nothing outside it is touched, and its own
    paint sets the colours.
    """
    lost = lost & outline
    if not lost.any():
        raise ValueError("no lost part is marked")
    view = window(lost, MULTIPLE)
    picture, good = _resize(photo[view], (outline & ~lost)[view], SIDE)
    height, width = photo.shape[:2]
    corner = view[1].start, view[0].start
    nothing = np.zeros_like(lost[view])
    masks = good, lost[view], nothing, outline[view]
    return Job(fingerprint, (width, height), corner, look, count, picture, *masks, PART_KIND)


def read_job(files: dict[str, bytes]) -> Job:
    words = json.loads(files["job.json"])
    masks = {name: _picture(files[f"{name}.png"], "L") > 127 for name in MASKS}
    job = Job(
        str(words["fingerprint"]),
        tuple(int(n) for n in words["size"]),
        tuple(int(n) for n in words["corner"]),
        str(words["look"]),
        int(words["count"]),
        _picture(files["picture.jpg"]),
        **masks,
        kind=str(words["kind"]),
    )
    (width, height), (left, top) = job.size, job.corner
    tall, wide = job.hair.shape
    if (
        not job.hairline.shape == job.outline.shape == job.hair.shape
        or job.kind not in (HAIR_KIND, PART_KIND)
        or job.healthy.shape != job.picture.shape[:2]
        or not (0 <= left <= width - wide and 0 <= top <= height - tall)
        or not 1 <= job.count <= MOST
    ):
        raise ValueError("the parts of the file don't fit together")
    return job


def paint_job(job: Job, painter: Painter, say=print) -> dict[str, bytes]:
    """Paint every version, and the strip at the hairline of each one.

    For a part, `painter` should be `paint_unseen`, so that it isn't shown the earlier fill.
    """
    sentence = HAIR.format(look=job.look) if job.kind == HAIR_KIND else part_sentence(job.look)
    size = job.picture.shape[1::-1]
    hair, line = (_shrink(mask, size) for mask in (job.hair, job.hairline))
    painted, strips = {}, {}
    # All the hair first: changing the sentence means loading an 8 GB model again.
    for n in range(1, job.count + 1):
        painted[n] = painter(job.picture, hair, sentence, None, n - 1)
        say(f"Painted version {n} of {job.count}")
    if line.any():
        view = window(line, MULTIPLE)
        sentence = HAIRLINE.format(colour=job.look)
        for n, raw in painted.items():
            whole = finish(raw, job.picture, hair, job.healthy)
            small, strip = _resize(whole[view], line[view], SIDE)
            raw_strip = painter(small, strip, sentence, None, n - 1)
            whole[view] = _fit(raw_strip, whole[view].shape[1::-1])
            strips[n] = whole
            say(f"Blended the hairline of version {n} of {job.count}")
    found = {f"version-{n}.png": _png(raw) for n, raw in painted.items()}
    return job.files() | found | {f"hairline-{n}.png": _png(raw) for n, raw in strips.items()}


def part_sentence(look: str) -> str:
    """What to paint first, then how. An empty `look` leaves it to the model."""
    return f"{look[0].upper()}{look[1:]}. {SENTENCE}" if look else SENTENCE


def fit_in(job: Job, files: dict[str, bytes], part: np.ndarray, healthy: np.ndarray) -> list:
    """Every version, fitted into `part`: the photo now, inside `job.view` and at full size."""
    height, width = job.hair.shape
    results = []
    for n in range(1, job.count + 1):
        painted = _fit(_picture(files[f"version-{n}.png"]), (width, height))
        if job.kind == PART_KIND:
            results.append(join(part, painted, job.hair, job.outline))
            continue
        good = healthy & ~job.hair & ~job.hairline
        result = finish(painted, part, job.hair, good)
        if f"hairline-{n}.png" in files:
            strip = _fit(_picture(files[f"hairline-{n}.png"]), (width, height))
            result = fade_in(result, job.hairline, strip, max(job.size))
        results.append(result)
    return results


def pack(files: dict[str, bytes]) -> bytes:
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return data.getvalue()


def unpack(data: bytes) -> dict[str, bytes]:
    """Read a file of versions. Nothing in it is written to disk."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if sum(entry.file_size for entry in archive.infolist()) > BIGGEST:
                raise ValueError("this file is too big")
            files = {name: archive.read(name) for name in archive.namelist()}
        job = read_job(files)
        missing = [n for n in range(1, job.count + 1) if f"version-{n}.png" not in files]
    except (zipfile.BadZipFile, KeyError, TypeError, OSError, json.JSONDecodeError):
        raise ValueError("this isn't a file of hair versions from the notebook") from None
    if missing:
        raise ValueError("some versions are missing, so the notebook may have stopped early")
    return files


def _shrink(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0


def _fit(picture: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    smaller = size[0] < picture.shape[1]
    return cv2.resize(picture, size, interpolation=cv2.INTER_AREA if smaller else cv2.INTER_CUBIC)


def _picture(data: bytes, mode: str = "RGB") -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(data)).convert(mode))


def _png(picture: np.ndarray) -> bytes:
    data = io.BytesIO()
    Image.fromarray(picture).save(data, "PNG", optimize=True)
    return data.getvalue()


def _jpeg(picture: np.ndarray) -> bytes:
    data = io.BytesIO()
    Image.fromarray(picture).save(data, "JPEG", quality=95, subsampling=0)
    return data.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description="Paint the versions the app asked for")
    parser.add_argument("job", type=Path, help="folder with the files of a job")
    parser.add_argument("out", type=Path, help="the zip to save")
    parser.add_argument("--versions", type=int, help="paint a different number of versions")
    given = parser.parse_args()
    from restoration.style.painter import paint, paint_unseen

    job = read_job({path.name: path.read_bytes() for path in given.job.iterdir()})
    if given.versions:
        job = replace(job, count=given.versions)
    painter = paint if job.kind == HAIR_KIND else paint_unseen
    files = paint_job(job, painter, lambda text: print(text, flush=True))
    given.out.parent.mkdir(parents=True, exist_ok=True)
    given.out.write_bytes(pack(files))
    print("Saved", given.out)


if __name__ == "__main__":
    main()

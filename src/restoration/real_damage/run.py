"""Run the app on 20 real damaged paintings and save before, marked and after pictures.

    python -m restoration.real_damage.run --name my-version

These paintings are only for testing. Never train on them. The photos come from museums that put
them in the public domain. `splits/real_damage.json` lists each source and licence.

A person approves marks in the app. Here a fixed rule stands in for them, so that two versions of
the app are compared fairly: approve every mark, except those lying mostly in a `leave` zone. The
zones cover things a person would reject, such as the wall behind a painting. Nothing is brushed in
by hand, so damage the app misses stays missed.
"""

import argparse
import hashlib
import inspect
import json
import os
import pickle
import ssl
import subprocess
import time
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import certifi
import cv2
import numpy as np

from restoration.saved import whole_file

LIST_PATH = Path("splits/real_damage.json")
PHOTOS_DIR = Path("data/real_damage")
OUTPUT_DIR = Path("outputs/real_damage")
MOSTLY = 0.5  # a mark is rejected if more than this share of it is in a `leave` zone
SHOWN_SIDE = 1600
PAINTED = "might_be_painted"
COLOURS = {  # red, green and blue. Kinds that aren't listed are drawn in white
    "missing_paint": (255, 60, 60),
    "thin_lines": (60, 160, 255),
    "specks": (255, 210, 0),
    "might_be_painted": (190, 230, 60),
    "faded_patches": (200, 90, 255),
    "worn_paint": (60, 200, 140),
}


def read_list(path: Path = LIST_PATH) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["paintings"]


def download(painting: dict) -> Path:
    path = PHOTOS_DIR / f"{painting['id']}.jpg"
    if not path.exists():
        security = ssl.create_default_context()
        security.load_verify_locations(certifi.where())
        with urllib.request.urlopen(painting["image"], timeout=120, context=security) as response:
            data = response.read()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(data)
        temporary.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != painting["sha256"]:
        raise ValueError(f"{path} is not the photo that was tested before")
    return path


def zone_mask(zones: list[dict], shape: tuple[int, int]) -> np.ndarray:
    """True inside any zone. Corners are shares of the width and height, so size doesn't matter."""
    height, width = shape
    mask = np.zeros(shape, np.uint8)
    for zone in zones:
        corners = np.array(zone["corners"], float) * [width, height]
        cv2.fillPoly(mask, [corners.round().astype(np.int32)], 1)
    return mask > 0


def choose(marks, leave: np.ndarray, skip: tuple[str, ...] = (PAINTED,)) -> set[int]:
    """The marks a person would plausibly approve: all but those mostly in a `leave` zone.

    The marks the app itself doubts are left alone too, as nobody is here to answer.
    """
    approved = set()
    for mark in marks.marks:
        if mark.kind in skip:
            continue
        left, top, width, height = mark.box
        box = np.s_[top : top + height, left : left + width]
        found = np.any([layer[box] == mark.id for layer in layers_of(marks)], axis=0)
        if found.any() and leave[box][found].mean() <= MOSTLY:
            approved.add(mark.id)
    return approved


def layers_of(marks) -> list[np.ndarray]:
    """Newer kinds of damage have a map of their own, so look at every map there is."""
    return [m for m in vars(marks).values() if isinstance(m, np.ndarray)]


def draw_marks(photo: np.ndarray, marks, approved: set[int]) -> np.ndarray:
    """Approved marks in colour. Rejected ones are left out."""
    picture = photo.astype(np.float32)
    kinds = {m.id: m.kind for m in marks.marks if m.id in approved}
    for kind in sorted(set(kinds.values()), key=lambda k: k not in ("faded_patches", "worn_paint")):
        ids = [n for n, k in kinds.items() if k == kind]
        found = np.any([np.isin(layer, ids) for layer in layers_of(marks)], axis=0)
        picture[found] = 0.35 * picture[found] + 0.65 * np.array(COLOURS.get(kind, (255,) * 3))
    return picture.astype(np.uint8)


def save(path: Path, picture: np.ndarray) -> None:
    scale = min(1.0, SHOWN_SIDE / max(picture.shape[:2]))
    small = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), small[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])


def save_sheet(folder: Path, levels: list) -> None:
    """Before and after side by side, so a rerun can be judged at a glance."""
    names = ["before", *[f"{level}-after" for level in levels]]
    pictures = [cv2.imread(str(folder / f"{name}.jpg")) for name in names]
    cv2.imwrite(str(folder / "sheet.jpg"), np.hstack(pictures), [cv2.IMWRITE_JPEG_QUALITY, 88])


def test_one(
    painting: dict, folder: Path, threads: int, only_look: bool, levels: list, skip=()
) -> dict:
    """Open one photo in the app, approve, repair at each setting, and save the pictures."""
    import torch

    from restoration.app.server import Session

    torch.set_num_threads(threads)
    cv2.setNumThreads(threads)
    folder = folder / painting["id"]
    folder.mkdir(parents=True, exist_ok=True)
    session, kept = Session(), folder / f"analysis-{app_version()}.pickle"
    started = time.time()
    if kept.exists():  # made by this program, for exactly the same version of the app
        session.photo, session.analysis = pickle.loads(kept.read_bytes())
    else:
        open_photo(session, download(painting))
        with whole_file(kept) as file:
            pickle.dump((session.photo, session.analysis), file)
        save(folder / "before.jpg", session.photo)
    result = {
        "app": app_version(),
        "id": painting["id"],
        "size": session.photo.shape[1::-1],
        "levels": {},
    }
    result["seconds_to_look"] = round(time.time() - started)
    leave = zone_mask(painting.get("leave", []), session.photo.shape[:2])
    for level in levels:
        marks = session.analysis.levels[level]
        approved = choose(marks, leave, (PAINTED, *skip))
        save(folder / f"{level}-marked.jpg", draw_marks(session.photo, marks, approved))
        if not only_look:
            started = time.time()
            session.repair(level, approved, None)
            after = repaired_picture(session)
            save(folder / f"{level}-after.jpg", after)
            cv2.imwrite(str(folder / f"{level}-after.png"), after[..., ::-1])
            changed = (after != session.photo).any(axis=2)
            result["levels"][level] = {
                "marks": dict(Counter(m.kind for m in marks.marks)),
                "approved": dict(Counter(m.kind for m in marks.marks if m.id in approved)),
                "changed_share": round(float(changed.mean()), 4),
                "seconds_to_repair": round(time.time() - started),
            }
    if not only_look:
        save_sheet(folder, levels)
        (folder / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    print(f"{painting['id']}: {result}", flush=True)
    return result


def open_photo(session, path: Path) -> None:
    """Newer versions of the app also want the file's name."""
    wanted = len(inspect.signature(session.open_photo).parameters)
    session.open_photo(*[path.read_bytes(), path.name][:wanted])


def repaired_picture(session) -> np.ndarray:
    """Newer versions of the app keep the picture together with how it was made."""
    if isinstance(session.repaired, np.ndarray):
        return session.repaired
    return session.repaired.repair.picture


def app_version() -> str:
    """The commit, and a code for any changes to tracked files since."""
    version = _git("describe", "--always", "--exclude", "*").decode().strip() or "unknown"
    changes = _git("diff", "HEAD", "--binary")
    return f"{version}-{hashlib.sha256(changes).hexdigest()[:8]}" if changes else version


def _git(*words: str) -> bytes:
    return subprocess.run(["git", *words], capture_output=True).stdout


def summarise(folder: Path, version: str) -> dict:
    """The results in a folder that this version of the app made, in one or several runs."""
    found = [json.loads(p.read_text()) for p in sorted(folder.glob("*/result.json"))]
    done = [r for r in found if r.get("app") == version]
    if len(done) < len(found):
        print(f"Left out {len(found) - len(done)} results from other versions of the app")
    return {"app": version, "paintings": done}


def main() -> None:
    parser = argparse.ArgumentParser(description="Test the app on real damaged paintings")
    parser.add_argument("--name", required=True, help="a folder name for this version of the app")
    parser.add_argument("--only", nargs="*", help="ids of the paintings to run, instead of all")
    parser.add_argument("--levels", nargs="*", default=["careful", "thorough"])
    parser.add_argument("--skip", nargs="*", default=[], help="kinds of damage to leave alone")
    parser.add_argument("--look", action="store_true", help="find the damage but don't repair it")
    parser.add_argument("--workers", type=int, default=1, help="each needs up to 4 GB of memory")
    # One painting at a time on every core is about twice as fast as one painting on each core.
    parser.add_argument("--threads", type=int, default=os.cpu_count(), help="for each worker")
    args = parser.parse_args()
    folder = OUTPUT_DIR / args.name
    paintings = [p for p in read_list() if not args.only or p["id"] in args.only]
    for painting in paintings:
        download(painting)
    job = partial(
        test_one,
        folder=folder,
        threads=args.threads,
        only_look=args.look,
        levels=args.levels,
        skip=args.skip,
    )
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(job, paintings))
    if not args.look:
        summary = summarise(folder, app_version())
        (folder / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(f"Saved in {folder}")


if __name__ == "__main__":
    main()

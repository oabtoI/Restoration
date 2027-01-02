"""The Met paintings used to train and test the varnish model.

    python -m restoration.varnish.paintings            # download them, about 3 GB, saved small
    python -m restoration.varnish.paintings --choose   # only to rebuild the list

Every artist is meant to be in one group only, so that the model is tested on artists it never saw.
See `one_name` for the few that slipped through.
"""

import argparse
import io
import json
import re
import ssl
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import certifi
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image, ImageCms

from restoration.marking.crops import IMAGE_URL, read_crops
from restoration.saved import whole_file
from restoration.varnish.colour import to_lab

LIST_PATH = Path("splits/varnish_paintings.json")
IMAGES_DIR = Path("data/varnish")
CATALOGUE = {
    "repo_id": "gaodrew/met-museum-no-images",
    "filename": "data/train-00000-of-00001.parquet",
    "repo_type": "dataset",
}
PER_ARTIST = 2
GROUPS = {"train": 600, "choose": 100, "test": 150}
LONGEST_SIDE = 640
EDGE = 0.03  # cut from each side, because some photos show a strip of frame or wall


def choose_paintings(seed: int = 0) -> dict[str, list[dict]]:
    """Oil and tempera paintings, at most two by each artist."""
    columns = ["object_id", "artist", "title", "object_name", "medium", "object_date"]
    path = hf_hub_download(**CATALOGUE)
    rows = pq.read_table(path, columns=columns).to_pylist()
    already_used = {crop.object_id for crop in read_crops()}  # kept for the speck test
    rng = np.random.default_rng(seed)
    by_artist: dict[str, list[dict]] = {}
    for n in rng.permutation(len(rows)):
        row = rows[n]
        medium, artist = (row["medium"] or "").lower(), row["artist"] or ""
        if not re.search(r"\b(oil|tempera)\b", medium):
            continue
        if not re.search(r"canvas|wood|panel", medium) or "Painting" not in (
            row["object_name"] or ""
        ):
            continue
        if "|" in artist:  # made by several people, who could end up in different groups
            continue
        if artist in ("", "nan") or row["object_id"] in already_used:
            continue
        works = by_artist.setdefault(one_name(artist), [])
        if len(works) < PER_ARTIST:
            works.append({key: row[key] for key in ("object_id", "artist", "title", "object_date")})
    artists = iter(rng.permutation(sorted(by_artist)))
    groups = {}
    for group, wanted in GROUPS.items():
        groups[group] = []
        while len(groups[group]) < wanted:
            groups[group] += by_artist[next(artists)]
    return groups


def one_name(artist: str) -> str:
    """ "Botticelli" and "Botticelli (Alessandro di Mariano Filipepi)" are one person.

    The list in use was made before this, and with paintings by several people. So six artists in
    it are both in training and in a test.
    """
    return re.sub(r" \([^)]*\)$", "", artist.strip())


def read_groups() -> dict[str, list[dict]]:
    return json.loads(LIST_PATH.read_text(encoding="utf-8"))


def save_small(object_id: int) -> bool:
    """Download one painting and keep a small copy. False if The Met's bucket doesn't have it."""
    path = IMAGES_DIR / f"{object_id}.png"
    if path.exists():
        return True
    security = ssl.create_default_context()
    security.load_verify_locations(certifi.where())
    try:
        url = IMAGE_URL.format(object_id=object_id)
        with urllib.request.urlopen(url, timeout=60, context=security) as response:
            photo = Image.open(io.BytesIO(response.read()))
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return False
        raise
    profile = photo.info.get("icc_profile")
    photo.draft("RGB", (2 * LONGEST_SIDE, 2 * LONGEST_SIDE))
    photo = photo.convert("RGB")
    photo.thumbnail((LONGEST_SIDE, LONGEST_SIDE), Image.Resampling.LANCZOS)
    if profile:
        try:
            source = ImageCms.ImageCmsProfile(io.BytesIO(profile))
            photo = ImageCms.profileToProfile(photo, source, ImageCms.createProfile("sRGB"))
        except (ImageCms.PyCMSError, OSError):
            pass  # a broken or non-RGB profile: use the colours as they are
    width, height = photo.size
    across, down = round(width * EDGE), round(height * EDGE)
    photo = photo.crop((across, down, width - across, height - down))
    with whole_file(path) as file:
        photo.save(file, format="PNG")
    return True


def read_group(group: str) -> dict[int, np.ndarray]:
    """The downloaded paintings of one group, as sRGB from 0 to 255."""
    paths = {
        row["object_id"]: IMAGES_DIR / f"{row['object_id']}.png" for row in read_groups()[group]
    }
    images = {n: np.asarray(Image.open(path)) for n, path in paths.items() if path.exists()}
    return {n: image for n, image in images.items() if is_colour_photo(image)}


def is_colour_photo(image: np.ndarray) -> bool:
    """Some Met photos are black and white. Any tint on those would be a giveaway."""
    a_and_b = to_lab(image[::4, ::4])[..., 1:]
    return bool(a_and_b.std(axis=(0, 1)).max() > 2.5)


def main() -> None:
    parser = argparse.ArgumentParser(description="Get the paintings for the varnish model")
    parser.add_argument("--choose", action="store_true", help="rebuild the list")
    if parser.parse_args().choose:
        LIST_PATH.write_text(json.dumps(choose_paintings(), indent=1, ensure_ascii=False) + "\n")
    for group, rows in read_groups().items():
        with ThreadPoolExecutor(6) as pool:
            got = list(pool.map(save_small, [row["object_id"] for row in rows]))
        print(f"{group}: {sum(got)} of {len(got)} paintings", flush=True)


if __name__ == "__main__":
    main()

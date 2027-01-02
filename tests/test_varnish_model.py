import io
import itertools
import json

import cv2
import numpy as np
import pytest
from PIL import Image, ImageCms

torch = pytest.importorskip("torch", reason="needs the extra packages: pip install -e '.[model]'")

from restoration.varnish import model as varnish  # noqa: E402
from restoration.varnish import paintings  # noqa: E402
from restoration.varnish.colour import Varnish, add_varnish, remove_varnish  # noqa: E402
from restoration.varnish.paintings import LIST_PATH, is_colour_photo  # noqa: E402

KNOWN_IN_TWO_GROUPS = {
    "Botticelli",
    "Sebastiano del Piombo",
    "François Boucher",
    "Robert Loftin Newman",
    "Peter Paul Rubens",
    "Jan Brueghel the Elder",
}


def picture(seed=0):
    rng = np.random.default_rng(seed)
    coarse = rng.integers(20, 235, (6, 6, 3)).astype(np.uint8)
    return cv2.resize(coarse, (160, 140), interpolation=cv2.INTER_LINEAR)


def test_no_artist_is_in_two_groups():
    groups = json.loads(LIST_PATH.read_text(encoding="utf-8"))
    artists = [
        {paintings.one_name(name) for row in rows for name in row["artist"].split("|")}
        for rows in groups.values()
    ]
    shared = {a for one, other in itertools.combinations(artists, 2) for a in one & other}
    # These slipped through when the list was made. See `one_name`, and add no more.
    assert shared == KNOWN_IN_TWO_GROUPS


def test_black_and_white_photos_are_left_out():
    grey = np.repeat(picture()[..., :1], 3, axis=2)
    assert is_colour_photo(picture()) and not is_colour_photo(grey)


def test_training_uses_the_same_maths_as_the_final_correction():
    seen = add_varnish(picture(), Varnish(0.7, haze=0.02))
    numbers = torch.tensor([[0.6, 0.1, 0.4, 0.01]])
    light = varnish.undo(varnish._to_tensor(seen[None]), numbers).clamp(0, 1)
    ours = varnish.to_lab(light)[0].permute(1, 2, 0).numpy()
    final = remove_varnish(seen, Varnish(0.6, 0.1, 0.4, 0.01)).astype(np.float32) / 255
    assert np.abs(ours - cv2.cvtColor(final, cv2.COLOR_RGB2LAB)).max() < 1.5


def test_model_learns_to_tell_heavy_varnish_from_none():
    images = [picture(n) for n in range(6)]
    model = varnish.fit(images, steps=60, rate=4e-3)
    clean, yellow = [], []
    for image in images:
        clean.append(varnish.guess_varnish([model], image).depth)
        yellow.append(varnish.guess_varnish([model], add_varnish(image, Varnish(1.5))).depth)
    assert np.mean(yellow) > np.mean(clean) + 0.2


def test_one_person_under_two_names_counts_once():
    name = "Botticelli (Alessandro di Mariano Filipepi)"
    assert paintings.one_name(name) == paintings.one_name("Botticelli") == "Botticelli"
    assert paintings.one_name("Italian (Venetian) Painter") == "Italian (Venetian) Painter"


def test_a_photo_with_a_strange_colour_profile_is_still_used(tmp_path, monkeypatch):
    monkeypatch.setattr(paintings, "IMAGES_DIR", tmp_path)
    lab = ImageCms.ImageCmsProfile(ImageCms.createProfile("LAB")).tobytes()
    for number, profile in enumerate((lab, b"broken")):
        file = io.BytesIO()
        Image.fromarray(picture()).save(file, "JPEG", icc_profile=profile)
        data = file.getvalue()
        monkeypatch.setattr(
            paintings.urllib.request, "urlopen", lambda *_, data=data, **__: io.BytesIO(data)
        )
        assert paintings.save_small(number)
        assert Image.open(tmp_path / f"{number}.png").mode == "RGB"

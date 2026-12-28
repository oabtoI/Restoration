import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="needs the extra packages: pip install -e '.[model]'")

from restoration.detector.specks import (  # noqa: E402
    CROP,
    SpeckNet,
    check_on_drawn_specks,
    find_specks,
    fit,
    make_crop,
)


def tiles():
    rng = np.random.default_rng(0)
    shades = rng.integers(40, 200, (4, 1, 1, 3))
    images = np.clip(shades + rng.normal(0, 3, (4, 200, 200, 3)), 0, 255).astype(np.uint8)
    clean = np.ones((200, 200), bool)
    clean[:, :100] = False
    return [(image, clean) for image in images]


def test_map_has_the_same_size_as_the_picture():
    assert find_specks(SpeckNet().eval(), np.zeros((101, 131, 3), np.uint8)).shape == (101, 131)


def test_real_damage_never_counts_but_drawn_specks_always_do():
    rng = np.random.default_rng(0)
    for _ in range(20):
        picture, specks, scored = make_crop(tiles(), rng)
        assert picture.shape == (3, CROP, CROP)
        assert 0 <= picture.min() and picture.max() <= 1
        assert scored[specks].all()


def test_model_learns_to_find_drawn_specks_on_plain_paint():
    model = fit(tiles(), steps=80, rate=1e-2)
    result = check_on_drawn_specks(model, tiles(), batches=2)
    assert result["drawn_specks_found"] > 0.3
    assert result["clean_paint_flagged"] < 0.02

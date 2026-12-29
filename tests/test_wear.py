import cv2
import numpy as np
import pytest

from restoration.repair.recolour import recolour
from restoration.varnish.colour import to_lab
from restoration.wear.areas import find_areas, join_background
from restoration.wear.colour import add_wear, random_grey, random_wear

SKIN, WALL = (205, 165, 125), (45, 42, 34)


def scene():
    """Warm skin with a shadow across it, a dark wall on the right, and their features."""
    picture = np.zeros((240, 320, 3), np.float32)
    picture[:, :160], picture[:, 160:] = SKIN, WALL
    picture[90:150, :160] *= 0.6  # the painted shadow
    picture += np.random.default_rng(0).normal(0, 2, (240, 320, 1))
    features = np.zeros((24, 32, 8), np.float32)
    features[:, :16, 0] = features[:, 16:, 1] = 1
    return picture.clip(0, 255).astype(np.uint8), features


def worn_scene():
    picture, features = scene()
    strength = np.zeros((240, 320), np.float32)
    strength[60:180, 60:260] = 0.6
    strength = cv2.GaussianBlur(strength, (0, 0), 6)
    grey = np.full(3, 125, np.float32)
    seen = add_wear(picture, strength, grey, np.random.default_rng(1))
    return picture, seen, strength, features


def test_only_approved_pixels_change():
    _, seen, strength, features = worn_scene()
    where = np.zeros(strength.shape, bool)
    where[80:160, 80:150] = True
    before = seen.copy()
    result = recolour(seen, where, strength, features).picture
    assert np.array_equal(result[~where], seen[~where]) and np.array_equal(seen, before)
    assert (result[where] != seen[where]).any()
    assert np.array_equal(recolour(seen, where, strength, features, amount=0).picture, seen)


def test_colour_comes_back_and_the_painted_shadow_stays():
    picture, seen, strength, features = worn_scene()
    result = recolour(seen, strength > 0.05, strength, features).picture
    real, worn, fixed = to_lab(picture), to_lab(seen), to_lab(result)
    skin, shadow, wall = np.s_[68:84, 80:140], np.s_[105:135, 80:140], np.s_[90:150, 180:240]
    mean = lambda lab, part: lab[part].reshape(-1, 3).mean(0)  # noqa: E731
    for part in (skin, shadow, wall):
        assert np.linalg.norm(mean(fixed, part) - mean(real, part)) < np.linalg.norm(
            mean(worn, part) - mean(real, part)
        )
    # The shadow is as much darker than the skin beside it as it was before the repair.
    gap = [mean(lab, skin)[0] - mean(lab, shadow)[0] for lab in (worn, fixed)]
    assert gap[1] > 0.8 * gap[0]
    assert mean(fixed, shadow)[0] < mean(worn, shadow)[0] + 1  # never lightened
    assert mean(fixed, wall)[0] < mean(worn, wall)[0] - 8  # grey over dark paint is brought down


def test_a_painting_with_no_clean_paint_is_refused():
    picture, features = scene()
    with pytest.raises(ValueError, match="clean paint"):
        recolour(picture, np.ones((240, 320), bool), np.full((240, 320), 0.8, np.float32), features)


def test_practice_wear_stays_in_range_and_leaves_sound_paint_alone():
    picture, _ = scene()
    for seed in range(10):
        rng = np.random.default_rng(seed)
        strength = random_wear(picture.shape[:2], rng)
        assert 0 <= strength.min() and strength.max() < 1
        seen = add_wear(picture, strength, random_grey(rng), rng)
        assert np.array_equal(seen[strength == 0], picture[strength == 0])


def test_areas_follow_what_is_alike_and_repeat_exactly():
    _, features = scene()
    areas = find_areas(features, (240, 320), count=2)
    assert areas.shape == (240, 320)
    assert len(np.unique(areas[:, :150])) == 1 and len(np.unique(areas[:, 170:])) == 1
    assert areas[0, 0] != areas[0, -1]
    assert np.array_equal(areas, find_areas(features, (240, 320), count=2))


def test_the_background_becomes_one_area_only_when_there_is_a_subject():
    areas = np.zeros((200, 200), np.int32)
    areas[:, 100:] = 1
    areas[60:, 50:150] = 2
    joined, behind = join_background(areas)
    assert behind == 0 and set(np.unique(joined)) == {0, 2}
    assert (joined[areas == 1] == 0).all() and (joined[areas == 2] == 2).all()
    landscape = np.repeat([0, 1, 1], [80, 60, 60])[:, None].repeat(200, axis=1)
    same, none = join_background(landscape)
    assert none is None and np.array_equal(same, landscape)


def test_a_higher_amount_repairs_thin_wear_more():
    _, seen, strength, features = worn_scene()
    thin = strength * 0.4
    moved = [
        np.abs(recolour(seen, thin > 0.05, thin, features, amount=a).picture.astype(int) - seen)
        for a in (0.5, 1, 2)
    ]
    assert moved[0].mean() < moved[1].mean() < moved[2].mean()

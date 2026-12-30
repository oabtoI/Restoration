import cv2
import numpy as np
import pytest

from restoration.style.surface import add_surface


@pytest.fixture
def cracked():
    """Skin on the left and cloth on the right, both finely lined, with a smooth repainted spot."""
    rng = np.random.default_rng(0)
    lines = np.sign(cv2.GaussianBlur(rng.normal(size=(300, 400)), (0, 0), 1.2)) * 12
    real = np.where((np.arange(400) < 200)[None, :, None], [190, 150, 120], [50, 60, 110])
    real = (real + lines[..., None] * np.where(np.arange(400) < 200, 1, 0)[None, :, None]).clip(0)
    holes = np.zeros((300, 400), bool)
    holes[110:190, 60:140] = True
    painted = np.where(holes[..., None], [190, 150, 120], real).astype(np.uint8)
    return painted, holes, real.astype(np.uint8)


def _roughness(picture, area):
    light = picture.astype(np.float32).mean(axis=2)
    return (light - cv2.GaussianBlur(light, (0, 0), 3))[area].std()


def test_a_smooth_spot_gets_the_surface_around_it(cracked):
    painted, holes, real = cracked
    result = add_surface(painted, holes)
    assert _roughness(painted, holes) < 0.3 * _roughness(real, holes)
    assert _roughness(result, holes) > 0.7 * _roughness(real, holes)
    assert np.abs(result[holes].mean(axis=0) - real[holes].mean(axis=0)).max() < 6
    np.testing.assert_array_equal(result[~holes], painted[~holes])
    np.testing.assert_array_equal(result, add_surface(painted, holes))  # the same every time


def test_it_only_copies_from_the_parts_own_paint(cracked):
    painted, holes, _ = cracked
    cloth = np.zeros_like(holes)
    cloth[:, 200:] = True  # smooth, unlike the skin right beside the spot
    assert _roughness(add_surface(painted, holes, cloth), holes) < 2


def test_without_enough_paint_nothing_changes(cracked):
    painted, holes, _ = cracked
    np.testing.assert_array_equal(add_surface(painted, holes, holes), painted)


def test_hair_is_not_copied_onto_skin():
    """Even where the strands are closer to the new paint in tone than the skin is."""
    grain = np.random.default_rng(1).normal(0, 2, (300, 400, 1))
    picture = np.full((300, 400, 3), 140.0) + grain
    picture[:, :200] += 25  # skin
    picture[:, 200:] += 12 * np.sin(np.arange(300) / 3.5)[:, None, None]  # hair
    holes = np.zeros((300, 400), bool)
    holes[100:200, 150:250] = True
    picture[holes] = 145
    result = add_surface(picture.clip(0, 255).astype(np.uint8), holes)
    middle = np.zeros_like(holes)
    middle[115:185, 165:215] = True
    assert _roughness(result, middle) < 2.2

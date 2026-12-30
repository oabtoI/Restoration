import numpy as np
import pytest

from restoration.varnish.colour import (
    NO_VARNISH,
    Varnish,
    add_varnish,
    colour_error,
    delta_e,
    random_varnish,
    remove_varnish,
    uneven,
)


def picture():
    return np.random.default_rng(0).integers(40, 230, (40, 50, 3)).astype(np.uint8)


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    # From the published test data for Delta E 2000 (Sharma, Wu and Dalal, 2005).
    [
        ((50, 2.6772, -79.7751), (50, 0, -82.7485), 2.0425),
        ((50, -1.3802, -84.2814), (50, 0, -82.7485), 1.0000),
        ((50, 0, 0), (50, -1, 2), 2.3669),
        ((50, 2.49, -0.001), (50, -2.49, 0.0009), 7.1792),
        ((50, 2.5, 0), (73, 25, -18), 27.1492),
        ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
        ((22.7233, 20.0904, -46.694), (23.0331, 14.973, -42.5619), 2.0373),
        ((2.0776, 0.0795, -1.135), (0.9033, -0.0636, -0.5514), 0.9082),
    ],
)
def test_delta_e_matches_the_published_values(a, b, expected):
    assert delta_e(np.array(a, float), np.array(b, float)) == pytest.approx(expected, abs=1e-4)


def test_varnish_takes_most_blue_and_least_red():
    white = np.full((4, 4, 3), 255, np.uint8)
    red, green, blue = add_varnish(white, Varnish(0.8))[0, 0].astype(int)
    assert red > green > blue


def test_removing_the_same_varnish_gives_the_picture_back():
    varnish = Varnish(0.8, haze=0.02)
    yellow = add_varnish(picture(), varnish)
    assert colour_error(yellow, picture()) > 5
    assert colour_error(remove_varnish(yellow, varnish), picture()) < 0.5


def test_strength_zero_or_no_varnish_changes_nothing():
    assert np.array_equal(remove_varnish(picture(), Varnish(0.8, haze=0.02), 0), picture())
    assert np.array_equal(remove_varnish(picture(), NO_VARNISH), picture())


def test_more_strength_moves_the_colours_further():
    moved = [
        colour_error(remove_varnish(picture(), Varnish(0.6), s), picture()) for s in (0.3, 0.6, 1)
    ]
    assert moved == sorted(moved) and moved[0] > 0


def test_random_varnish_is_repeatable_and_stays_in_range():
    rng = np.random.default_rng(1)
    for _ in range(50):
        varnish = random_varnish(rng)
        assert 0 <= varnish.haze <= 0.03
        assert varnish.red < varnish.green < 1
    assert random_varnish(np.random.default_rng(3)) == random_varnish(np.random.default_rng(3))
    assert uneven((30, 40), rng).shape == (30, 40)

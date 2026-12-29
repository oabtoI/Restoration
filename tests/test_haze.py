import numpy as np
import pytest

from restoration.haze.colour import add_cracks, add_haze, lift_haze, random_colour, random_haze
from restoration.repair import restore as restore_module
from restoration.repair.record import GUESSED, RECOVERED
from restoration.repair.restore import HIDDEN, SHOWS, Haze, restore


def painting(shape=(120, 100)):
    return np.random.default_rng(0).integers(20, 235, (*shape, 3)).astype(np.uint8)


def test_lifting_thin_haze_brings_the_paint_back():
    rng = np.random.default_rng(1)
    colour, strength = random_colour(rng), np.full((120, 100), 0.6, np.float32)
    seen = add_haze(painting(), strength, colour)
    lifted = lift_haze(seen, strength, colour, most=np.inf)
    assert np.abs(lifted.astype(int) - painting()).max() <= 2
    assert np.abs(seen.astype(int) - painting()).mean() > 20


def test_no_haze_changes_nothing():
    clear = np.zeros((120, 100), np.float32)
    assert np.array_equal(lift_haze(painting(), clear, np.full(3, 230.0)), painting())


def test_made_up_haze_and_cracks_stay_in_range():
    for seed in range(10):
        rng = np.random.default_rng(seed)
        strength = random_haze((120, 100), rng)
        assert strength.shape == (120, 100) and 0 <= strength.min() and strength.max() < 1
        cracked, cracks = add_cracks(painting(), strength > 0.2, rng)
        assert not cracks[strength <= 0.2].any()
        assert np.array_equal(cracked[~cracks], painting()[~cracks])


@pytest.fixture
def filled(monkeypatch):
    """Paints every hole with the number 7, and remembers which pixels were filled."""
    masks = []

    def pretend_fill(image, mask, progress=None):
        masks.append(mask)
        result = image.copy()
        result[mask] = 7
        return result

    monkeypatch.setattr(restore_module, "fill", pretend_fill)
    return masks


def test_thin_haze_is_lifted_and_thick_haze_is_filled_only_where_approved(filled):
    smooth = np.full((200, 200, 3), 90, np.uint8)
    strength = np.full((200, 200), SHOWS - 0.001, np.float32)
    strength[80:120, 80:120] = HIDDEN + 0.2
    haze = Haze(strength, np.array([230.0, 230, 235], np.float32))
    seen = add_haze(smooth, strength, haze.colour)
    faded, damage = np.zeros((2, 200, 200), bool)
    faded[20:180, 20:180] = True
    damage[10:12, 10:90] = True
    repair = restore(seen, damage, faded, haze)
    result = repair.picture
    assert np.array_equal(result[~(faded | damage)], seen[~(faded | damage)])
    assert (result[90:110, 90:110] == 7).all() and (result[damage] == 7).all()
    thin = result[30:60, 30:170].astype(int)
    assert np.abs(thin - 90).max() <= 2 and np.abs(seen[30:60, 30:170].astype(int) - 90).min() > 20
    certainty = repair.certainty()
    assert (certainty[90:110, 90:110] == GUESSED).all() and (certainty[damage] == GUESSED).all()
    assert (certainty[30:60, 30:170] == RECOVERED).all()
    assert np.array_equal(certainty > 0, faded | damage)
    # The fill never copies from hazy paint, even haze that was thin enough to lift.
    assert filled[-1][faded].all() and filled[-1][damage].all()


def test_haze_over_the_whole_picture_is_refused(filled):
    haze = Haze(np.full((50, 50), 0.9, np.float32), np.full(3, 230.0))
    with pytest.raises(ValueError, match="clear paint"):
        restore(painting((50, 50)), np.zeros((50, 50), bool), np.ones((50, 50), bool), haze)


def test_without_an_approved_patch_the_haze_stays(filled):
    haze = Haze(np.full((120, 100), 0.5, np.float32), np.full(3, 230.0))
    damage = np.zeros((120, 100), bool)
    damage[5, 5] = True
    for faded in (None, np.zeros_like(damage)):
        result = restore(painting(), damage, faded, haze).picture
        assert np.array_equal(result[~damage], painting()[~damage])

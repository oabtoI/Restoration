import numpy as np
import pytest

from restoration.repair.record import GUESSED, METHODS, RECOVERED, UNTOUCHED, How, recorded


def test_every_method_is_described():
    assert set(METHODS) == set(How) - {How.UNTOUCHED}
    assert all(m.name and m.based_on for m in METHODS.values())


def test_the_record_always_matches_what_changed():
    photo = np.full((4, 3, 3), 100, np.uint8)
    picture = photo + np.uint8(5)
    picture[1:3, 0] = 100
    how = np.zeros((4, 3), int)
    how[1], how[2] = How.HAZE_LIFTED, How.FILLED
    repair = recorded(photo, picture, how)
    # Rows 0 and 3 were changed without a record, so the photo is put back.
    assert np.array_equal(repair.picture[[0, 3]], photo[[0, 3]])
    # Lifting that changed nothing is not a change. A guess is a guess even when it matches.
    assert repair.certainty().tolist() == [
        [UNTOUCHED] * 3,
        [UNTOUCHED, RECOVERED, RECOVERED],
        [GUESSED] * 3,
        [UNTOUCHED] * 3,
    ]


def test_an_undescribed_method_is_refused():
    photo = np.zeros((2, 2, 3), np.uint8)
    with pytest.raises(ValueError, match="99"):
        recorded(photo, photo, np.full((2, 2), 99))

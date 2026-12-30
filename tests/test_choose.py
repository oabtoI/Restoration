import numpy as np
import pytest

from restoration.style.choose import for_the_painter

FACE = ((60.0, 40.0, 60.0, 80.0), 0.95)


@pytest.fixture
def photo():
    return np.full((200, 300, 3), 128, np.uint8)


def _loss(top, bottom, left, right):
    lost = np.zeros((200, 300), bool)
    lost[top:bottom, left:right] = True
    return lost


def test_a_lost_part_of_a_face_goes_to_the_painter_whole(photo):
    lost = _loss(70, 100, 80, 140)  # runs from the face into the background
    np.testing.assert_array_equal(for_the_painter(photo, lost, lambda _: [FACE]), lost)


def test_lama_keeps_losses_away_from_the_face(photo):
    nose, sky = _loss(70, 100, 70, 110), _loss(20, 60, 220, 280)
    chosen = for_the_painter(photo, nose | sky, lambda _: [FACE])
    np.testing.assert_array_equal(chosen, nose)


@pytest.mark.parametrize(
    "faces, lost",
    [
        ([], _loss(70, 100, 70, 110)),  # no face
        ([(FACE[0], 0.7)], _loss(70, 100, 70, 110)),  # not sure enough
        ([FACE], _loss(80, 85, 88, 93)),  # only a speck of it is lost
        ([FACE], _loss(0, 0, 0, 0)),  # nothing is lost
    ],
)
def test_lama_keeps_everything_else(photo, faces, lost):
    assert not for_the_painter(photo, lost, lambda _: faces).any()

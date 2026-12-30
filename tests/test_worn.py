import numpy as np
import pytest

pytest.importorskip("torch", reason="needs the extra packages: pip install -e '.[model]'")

from restoration.style.recover import Recovered  # noqa: E402
from restoration.style.worn import rebuild_worn  # noqa: E402


@pytest.fixture
def scene():
    photo = np.full((200, 260, 3), 120, np.uint8)
    worn = np.zeros((200, 260), bool)
    worn[60:140, 60:200] = True
    photo[worn] = 230
    return photo, worn


def _look(picture, area):
    """Finds dark paint on the left and light paint on the right."""
    under = np.where(np.arange(picture.shape[1])[None, :, None] < 130, 30, 160)
    found = np.where(area[..., None], under, picture).astype(np.uint8)
    return Recovered(found, area.astype(np.float32))


def test_the_painter_sees_what_was_found_and_not_the_wear(scene):
    photo, worn = scene
    shown = []

    def painter(picture, area, sentence, reference, seed):
        shown.append((picture[area], sentence))
        return picture

    done = rebuild_worn(photo, worn, ~worn, painter, "dark hair", look=_look)
    inside, sentence = shown[0]
    assert sentence == "dark hair" and inside.max() < 200
    assert abs(int(done.picture[100, 90, 0]) - 30) < 12
    assert abs(int(done.picture[100, 170, 0]) - 160) < 12
    assert np.array_equal(done.guessed, worn)
    assert np.array_equal(done.picture[~worn], photo[~worn])


def test_no_worn_area_means_no_change(scene):
    photo, worn = scene

    def never(*_):
        raise AssertionError("there is nothing to paint")

    done = rebuild_worn(photo, np.zeros_like(worn), worn, never, "dark hair", look=_look)
    assert np.array_equal(done.picture, photo) and not done.guessed.any()

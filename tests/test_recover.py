import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="needs the extra packages: pip install -e '.[model]'")

from restoration.style.recover import WEIGHTS, RecoverNet, damage, recover  # noqa: E402
from restoration.varnish.colour import to_lab  # noqa: E402


def painting(side=256):
    """Soft dark and light shapes, with a pale face in the middle."""
    rng = np.random.default_rng(3)
    small = rng.uniform(15, 90, (6, 6, 3)).astype(np.float32)
    picture = cv2.resize(small, (side, side), interpolation=cv2.INTER_CUBIC)
    cv2.circle(picture, (side // 2, side // 2), side // 6, (205, 165, 140), -1)
    return picture.clip(0, 255).astype(np.uint8)


def test_made_up_damage_stays_in_its_area():
    real = painting()
    for seed in range(5):
        seen, area = damage(real, np.random.default_rng(seed))
        assert area.any() and not area.all()
        assert np.abs(seen.astype(int) - real)[area].mean() > 5


@pytest.mark.parametrize("shape", [(90, 300), (700, 520)])
def test_recovering_never_touches_the_rest_of_the_photo(shape):
    photo = np.random.default_rng(0).integers(0, 255, (*shape, 3)).astype(np.uint8)
    area = np.zeros(shape, bool)
    area[20:60, 30:200] = True
    found = recover(photo, area, RecoverNet())
    assert np.array_equal(found.picture[~area], photo[~area])
    assert not found.sure[~area].any() and 0 <= found.sure.min() and found.sure.max() <= 1
    nothing = recover(photo, area & False, RecoverNet())
    assert np.array_equal(nothing.picture, photo) and not nothing.sure.any()


@pytest.mark.skipif(not WEIGHTS.exists(), reason="the network has not been trained")
def test_the_trained_network_gets_closer_to_the_real_paint():
    real, before, after = painting(), [], []
    for seed in range(4):
        seen, area = damage(real, np.random.default_rng(seed))
        truth = to_lab(real)[area]
        found = recover(seen, area).picture
        before.append(np.linalg.norm(to_lab(seen)[area] - truth, axis=1).mean())
        after.append(np.linalg.norm(to_lab(found)[area] - truth, axis=1).mean())
    assert np.mean(after) < 0.7 * np.mean(before)

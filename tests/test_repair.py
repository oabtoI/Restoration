import numpy as np
import pytest

from restoration.repair import fill as repair


class FakeLama:
    """Paints every hole grey, so the tests need no download."""

    def setInput(self, blob, name):  # noqa: N802
        setattr(self, name, blob)

    def forward(self):
        assert self.image.shape == (1, 3, 512, 512) and self.mask.shape == (1, 1, 512, 512)
        return np.where(self.mask > 0, 128.0, self.image * 255).astype(np.float32)


@pytest.fixture(autouse=True)
def lama(monkeypatch):
    monkeypatch.setattr(repair, "_lama", FakeLama)


@pytest.mark.parametrize("shape", [(300, 200), (512, 512), (700, 1300)])
@pytest.mark.parametrize("hole", [4, 60, 150])
def test_nothing_outside_the_approved_mask_changes(shape, hole):
    image = np.random.default_rng(0).integers(0, 256, (*shape, 3)).astype(np.uint8)
    mask = np.zeros(shape, bool)
    mask[20 : 20 + hole, 10 : 10 + hole] = True
    before = image.copy()
    result = repair.fill(image, mask)
    assert np.array_equal(result[~mask], image[~mask])
    assert (result[mask] != image[mask]).any()
    assert np.array_equal(image, before)


def test_no_approved_damage_returns_the_same_picture():
    image = np.random.default_rng(0).integers(0, 256, (40, 50, 3)).astype(np.uint8)
    assert np.array_equal(repair.fill(image, np.zeros((40, 50), bool)), image)


def test_wrong_masks_are_refused():
    image = np.zeros((40, 50, 3), np.uint8)
    with pytest.raises(ValueError):
        repair.fill(image, np.zeros((40, 50), np.uint8))
    with pytest.raises(ValueError):
        repair.fill(image, np.ones((40, 50), bool))

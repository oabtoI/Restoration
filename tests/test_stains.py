import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="needs the extra packages: pip install -e '.[model]'")

from restoration.baselines.unusualness import PATCH  # noqa: E402
from restoration.detector.model import FEATURES  # noqa: E402
from restoration.detector.prepare import Prepared  # noqa: E402
from restoration.detector.stains import (  # noqa: E402
    CROP,
    StainCrops,
    draw_stains,
    find_stains,
    fit,
    ranking,
)

ROWS, COLS = 20, 24


def artwork(seed: int, stain_class: int) -> Prepared:
    """The left half is stained, and the features say so."""
    rng = np.random.default_rng(seed)
    labels = np.zeros((ROWS * PATCH, COLS * PATCH), np.uint8)
    labels[:, : COLS * PATCH // 2] = stain_class
    features = rng.normal(size=(ROWS, COLS, FEATURES)).astype(np.float16)
    features[:, : COLS // 2, :20] += 4 * (stain_class in (6, 10))
    return Prepared(rng.integers(0, 256, (*labels.shape, 3), np.uint8), labels, features)


def test_drawn_stains_are_marked_only_where_the_picture_changed():
    image = np.full((900, 700, 3), 180, np.uint8)
    marked_any = False
    for seed in range(5):
        result, marked, unclear = draw_stains(image, np.random.default_rng(seed))
        change = np.abs(result.astype(int) - image).mean(axis=2)
        assert change[marked].min(initial=255) >= 10 and not (marked & unclear).any()
        marked_any |= marked.any()
    assert marked_any


def test_white_haze_is_never_marked_as_a_stain():
    black = np.zeros((900, 700, 3), np.uint8)
    seen = False
    for seed in range(8):
        result, marked, _ = draw_stains(black, np.random.default_rng(seed))
        # Dirt is at most a dark grey here, so anything lighter must be haze.
        seen |= (result.mean(axis=2) > 90).any()
        assert not marked[result.mean(axis=2) > 90].any()
    assert seen


@pytest.mark.parametrize("stain_class", [6, 10, 1])
def test_crops_count_only_dirt_and_stains(stain_class):
    image, features, truth, scored = StainCrops([artwork(0, stain_class)], 0).crop(on_stain=True)
    side = CROP * PATCH
    assert image.shape == (3, side, side) and features.shape == (FEATURES, CROP, CROP)
    assert truth.shape == scored.shape == (1, side, side)
    assert truth.any() == (stain_class != 1)


def test_ranking_goes_from_zero_to_one():
    truth = np.array([True, True, False, False])
    assert ranking(np.array([0.9, 0.8, 0.2, 0.1]), truth) == 1
    assert ranking(np.array([0.1, 0.2, 0.8, 0.9]), truth) == 0
    assert ranking(np.full(4, 0.5), truth) == 0.5


def test_the_model_learns_from_a_few_steps():
    model = fit([(StainCrops([artwork(0, 10), artwork(1, 6)], 0), 4)], steps=40, seed=0)
    unseen = artwork(2, 10)
    assert ranking(find_stains(model, unseen), unseen.labels == 10) > 0.9

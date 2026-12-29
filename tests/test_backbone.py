import json

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="needs the extra packages: pip install -e '.[model]'")

from restoration.backbone.adapt import CROP, RandomCrops  # noqa: E402
from restoration.backbone.compare import average  # noqa: E402
from restoration.detector.others import other_artworks  # noqa: E402
from restoration.splits import SPLIT_PATH  # noqa: E402


@pytest.mark.parametrize("shape", [(CROP, CROP), (900, 300)])
def test_crops_have_one_size_and_know_their_painting(shape):
    images = [np.full((*shape, 3), shade, np.uint8) for shade in (10, 240)]
    crops = RandomCrops(images, length=8, seed=0)
    for position in range(len(crops)):
        crop, number = crops[position]
        assert crop.shape == (3, CROP, CROP) and crop.dtype == torch.float32
        assert number == position % 2
        assert (crop.mean() > 0) == (number == 1)


def test_the_same_seed_gives_the_same_crops():
    image = np.random.default_rng(0).integers(0, 256, (400, 400, 3), np.uint8)
    first, second = (RandomCrops([image], 4, seed=5)[3][0] for _ in range(2))
    assert torch.equal(first, second)


def test_scores_are_averaged_for_each_painting():
    runs = [
        {"paintings": {"a": {"f1": f1, "ranking": 0.5}, "b": {"f1": None, "ranking": None}}}
        for f1 in (0.2, 0.4)
    ]
    result = average(runs)["paintings"]
    assert result["a"]["f1"] == pytest.approx(0.3)
    assert result["b"]["f1"] is None


def test_other_artworks_are_never_paintings_from_the_test():
    folds = json.loads(SPLIT_PATH.read_text())["folds"]
    others = set(other_artworks())
    assert len(others) > 300
    assert not others & {i for ids in folds for i in ids}

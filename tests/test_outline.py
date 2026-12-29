from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="needs the extra packages: pip install -e '.[model]'")

from restoration.select.evaluate import middle, overlap, pieces, summary  # noqa: E402
from restoration.select.outline import SIDE, Outliner, tidy  # noqa: E402


def test_tidying_keeps_only_what_was_clicked():
    mask = np.zeros((500, 500), bool)
    mask[100:200, 100:200] = True
    mask[150, 150] = False  # a pinhole
    mask[300:400, 300:400] = True  # looks alike, but nobody clicked it
    one = tidy(mask, [(120, 120)])
    assert one[100:200, 100:200].mean() > 0.99 and one[150, 150] and not one[250:].any()
    both = tidy(mask, [(120, 120), (350, 350)])
    assert both[300:400, 300:400].mean() > 0.99
    assert not tidy(mask, [(450, 50)]).any()
    speck = np.zeros((500, 500), bool)
    speck[10, 10] = True
    assert tidy(speck, [(10, 10)])[10, 10]


class PretendSam:
    """Outlines the left or right half, whichever was clicked, in the shapes SAM 2 uses."""

    def get_image_embeddings(self, batch):
        assert batch.shape == (1, 3, SIDE, SIDE)
        return [batch]

    def __call__(self, image_embeddings, input_points, input_labels):
        self.points, self.labels = input_points, input_labels
        masks = -torch.ones(1, 1, 3, 256, 256)
        half = slice(0, 128) if input_points[0, 0, 0, 0] < SIDE / 2 else slice(128, 256)
        masks[0, 0, 0, :, half] = 1  # the largest comes first, so it has to be sorted
        masks[0, 0, 1, 100:140, half] = 1
        masks[0, 0, 2, 60:180, half] = 1
        return SimpleNamespace(pred_masks=masks, iou_scores=torch.tensor([[[0.1, 0.2, 0.3]]]))


def test_clicks_land_in_the_right_place_and_outlines_go_from_small_to_large():
    model = PretendSam()
    outliner = Outliner(model, np.zeros((600, 300, 3), np.uint8), zoom=False)
    masks, best = outliner.outline([(225, 300, True), (10, 10, False)], (150, 300))
    assert model.points[0, 0, 0].tolist() == [SIDE * 0.75, SIDE * 0.5]
    assert model.labels.tolist() == [[[1, 0]]]
    assert len(masks) == 3 and masks[0].shape == (300, 150) and best == 1
    assert masks[0].sum() < masks[1].sum() < masks[2].sum()
    assert all(m[150, 112] and not m[:, :70].any() for m in masks)


class PretendDot(PretendSam):
    """Outlines a dot in the middle, or everything the second time around."""

    def __call__(self, image_embeddings, input_points, input_labels):
        self.points = input_points
        masks = -torch.ones(1, 1, 3, 256, 256)
        masks[0, 0, :, 118:138, 118:138] = 1
        masks[0, 0, 2] = 1
        return SimpleNamespace(pred_masks=masks, iou_scores=torch.tensor([[[0.5, 0.4, 0.9]]]))


def test_a_close_up_finds_small_things_and_drops_outlines_it_cuts_off():
    image = np.zeros((900, 900, 3), np.uint8)
    outliner = Outliner(PretendDot(), image)
    masks, best = outliner.outline([(450, 450, True)])
    # A dot from the close-up, the same dot three times larger from the whole view, and everything.
    # The close-up's own "everything" runs off its edge, so it is not offered.
    widths = [int(m.any(axis=0).sum()) for m in masks]
    assert len(masks) == 3 and widths[2] == 900 and best == 0
    assert 20 <= widths[0] <= 27 and 65 <= widths[1] <= 75
    assert masks[0][450, 450] and not masks[0][450, 480]
    close = outliner.close
    outliner.outline([(450, 450, True), (500, 500, False)])
    assert outliner.close is close  # read once
    # A click outside the close-up can only be answered from the whole view.
    masks, _ = outliner.outline([(450, 450, True), (10, 10, False)])
    assert min(m.any(axis=0).sum() for m in masks) >= 65


def test_a_click_that_finds_nothing_gives_an_empty_outline():
    outliner = Outliner(PretendDot(), np.zeros((900, 900, 3), np.uint8), zoom=False)
    outliner.model.__class__ = type("Nothing", (PretendSam,), {"__call__": _nothing})
    masks, best = outliner.outline([(5, 5, True)])
    assert len(masks) == 1 and best == 0 and not masks[0].any()


def _nothing(self, **asked):
    return SimpleNamespace(
        pred_masks=-torch.ones(1, 1, 3, 256, 256), iou_scores=torch.tensor([[[0.1, 0.2, 0.3]]])
    )


def test_the_scores_of_the_outline_test():
    missing = np.zeros((1000, 1000), bool)
    missing[100:200, 100:300] = missing[500:520, 500:520] = missing[900, 900] = True
    found = pieces(missing)
    assert [int(p.sum()) for p in found] == [20_000, 400]
    x, y = middle(found[0])
    assert 148 <= y <= 151 and 148 <= x <= 251
    assert overlap(found[0], found[0]) == 1 and overlap(found[0], found[1]) == 0
    rows = [
        {"way": "a", "share": 0.0001, "iou": [0.2, 0.8, 0.4], "best": 2, "seconds": [1, 0.1]},
        {"way": "a", "share": 0.1, "iou": [0.6], "best": 0, "seconds": [1, 0.1]},
    ]
    result = summary(rows)["a"]
    assert result["first"]["mean_iou"] == 0.5 and result["first"]["mean_iou_small"] == 0.4
    assert result["best_offered"]["mean_iou"] == 0.7 and result["first"]["at_least_half"] == 0.5

import numpy as np
import pytest

from restoration.baselines.crack_filter import crack_scores
from restoration.baselines.evaluate import (
    BINS,
    choose,
    counts_at,
    evaluate,
    f1_curve,
    ranking,
    score_painting,
    tally,
    to_bins,
)
from restoration.baselines.unusualness import TILE, tile_starts, unusual_scores
from restoration.labels import BACKGROUND, damage_mask, group_mask, group_scored_mask, scored_mask
from restoration.metrics import count

LABELS = np.random.default_rng(0).choice([0, 0, 0, 2, 9, 10, 12, BACKGROUND], size=(40, 60))
LABELS = LABELS.astype(np.uint8)
SCORES = np.random.default_rng(1).random((40, 60), dtype=np.float32)


def test_crack_filter_finds_thin_dark_lines_only():
    image = np.full((200, 200, 3), 180, np.uint8)
    image[:, 50:53] = 40  # a thin dark line
    image[:, 120:180] = 40  # a wide dark shape
    scores = crack_scores(image, long_side=200, width=15)
    assert scores[100, 51] > 0.3
    assert scores[100, 150] == 0
    assert scores[100, 20] == 0


def test_large_paintings_are_shrunk_but_small_ones_are_not_enlarged():
    image = np.zeros((300, 600, 3), np.uint8)
    assert crack_scores(image, long_side=200, width=7).shape == (100, 200)
    assert crack_scores(image, long_side=2000, width=7).shape == (300, 600)


@pytest.mark.parametrize("length", [TILE, TILE + 1, 2 * TILE, 148])
def test_tiles_cover_every_patch(length):
    covered = {start + i for start in tile_starts(length) for i in range(TILE)}
    assert covered == set(range(length))


def test_the_odd_patch_is_the_most_unusual():
    features = np.tile([1.0, 0.0], (10, 12, 1)).astype(np.float32)
    features[4, 7] = [0.0, 1.0]
    for scores in unusual_scores(features, shares=(0.05, 0.5), chunk=50).values():
        assert scores.shape == (10, 12)
        assert np.unravel_index(scores.argmax(), scores.shape) == (4, 7)
        assert scores[0, 0] == pytest.approx(0, abs=1e-6)


def test_repeated_damage_is_unusual_only_when_compared_with_many_patches():
    features = np.tile([1.0, 0.0], (20, 20, 1)).astype(np.float32)
    features[0, ::4] = features[19, ::4] = [0.0, 1.0]
    scores = unusual_scores(features, shares=(0.01, 0.5))
    assert scores[0.01][0, 0] == pytest.approx(0, abs=1e-6)
    assert scores[0.5][0, 0] > 0.9


@pytest.mark.parametrize("target", ["any_damage", "missing_paint", "thin_lines", "surface_marks"])
@pytest.mark.parametrize("cutoff", [0, 100, BINS - 1])
def test_table_gives_the_same_counts_as_comparing_masks(target, cutoff):
    bins = to_bins(SCORES, LABELS.shape)
    if target == "any_damage":
        truth, scored = damage_mask(LABELS), scored_mask(LABELS)
    else:
        truth, scored = group_mask(LABELS, target), group_scored_mask(LABELS)
    table = tally(bins, LABELS)
    expected = count(bins >= cutoff, truth, scored)
    assert counts_at(table, target, cutoff) == expected
    assert f1_curve(table, target)[cutoff] == pytest.approx(expected.f1)


def test_painting_without_the_damage_has_no_f1():
    labels = np.zeros((40, 60), np.uint8)
    result = score_painting(tally(to_bins(SCORES, labels.shape), labels), "thin_lines", 256)
    assert result["f1"] is None
    assert result["flagged_share"] == pytest.approx(0.5, abs=0.05)


def table_for(good: bool) -> np.ndarray:
    """A painting that a cut-off of one half separates perfectly, or gets exactly backwards."""
    labels = np.zeros((10, 10), np.uint8)
    labels[0], labels[1], labels[2] = 2, 6, 9  # one kind from each damage group
    scores = np.where((labels > 0) == good, 0.8, 0.2).astype(np.float32)
    return tally(to_bins(scores, labels.shape), labels)


def test_ranking_is_one_when_perfect_and_half_when_there_is_no_signal():
    assert ranking(table_for(True), "any_damage") == 1
    assert ranking(table_for(False), "any_damage") == 0
    labels = np.zeros((10, 10), np.uint8)
    labels[0] = 2
    flat = tally(to_bins(np.full((10, 10), 0.5, np.float32), labels.shape), labels)
    assert ranking(flat, "any_damage") == 0.5


def test_choose_picks_the_setting_that_separates_damage():
    setting, cutoff = choose(
        {"bad": table_for(False)[None], "good": table_for(True)[None]}, "any_damage"
    )
    assert setting == "good"
    assert 0.2 * BINS < cutoff <= 0.8 * BINS


def test_a_painting_never_helps_choose_its_own_settings():
    """The last painting suits setting b, but the others suit a, so it must be tested with a."""
    tables = {}
    for name in ("p0", "p1", "p2", "odd"):
        good = name != "odd"
        tables[name] = {
            f"{method}/{setting}": table_for(good == (setting == "a"))
            for method in ("crack_filter", "unusualness")
            for setting in ("a", "b")
        }
    result = evaluate(tables, [["p0"], ["p1", "p2"], ["odd"]])["any_damage"]["crack_filter"]
    assert result["chosen_per_fold"][2]["setting"] == "a"
    assert result["paintings"]["odd"]["f1"] < 0.5

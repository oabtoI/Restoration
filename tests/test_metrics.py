import math

import numpy as np
import pytest

from restoration.metrics import Counts, count, paired_bootstrap, tolerant_f1


def mask(rows):
    return np.array(rows, dtype=bool)


def test_scores_match_a_hand_worked_example():
    # 100 damaged pixels; the model marks 80 and gets 60 right.
    truth = np.zeros(1000, dtype=bool)
    truth[:100] = True
    pred = np.zeros(1000, dtype=bool)
    pred[40:120] = True
    result = count(pred, truth)
    assert result == Counts(tp=60, fp=20, fn=40)
    assert result.precision == 0.75
    assert result.recall == 0.60
    assert result.f1 == pytest.approx(2 / 3)
    assert result.iou == pytest.approx(0.5)


def test_finding_nothing_scores_zero_even_though_most_pixels_are_right():
    truth = np.zeros(100, dtype=bool)
    truth[:5] = True
    assert count(np.zeros(100, dtype=bool), truth).f1 == 0


def test_pixels_outside_the_artwork_are_ignored():
    pred = mask([[1, 1], [0, 1]])
    truth = mask([[1, 0], [0, 0]])
    scored = mask([[1, 0], [1, 0]])
    assert count(pred, truth, scored) == Counts(tp=1, fp=0, fn=0)


def test_f1_is_undefined_when_there_is_no_damage_and_none_predicted():
    empty = np.zeros((3, 3), dtype=bool)
    assert math.isnan(count(empty, empty).f1)
    assert math.isnan(tolerant_f1(empty, empty, 2))


def test_counts_add_up_across_paintings():
    assert Counts(1, 2, 3) + Counts(10, 20, 30) == Counts(11, 22, 33)


def test_tolerance_forgives_a_shifted_crack_but_not_a_distant_one():
    truth = np.zeros((50, 50), dtype=bool)
    truth[:, 20] = True
    shifted, distant = np.roll(truth, 2, axis=1), np.roll(truth, 15, axis=1)
    assert count(shifted, truth).f1 == 0
    assert tolerant_f1(shifted, truth, tolerance=2) == 1
    assert tolerant_f1(shifted, truth, tolerance=1) == 0
    assert tolerant_f1(distant, truth, tolerance=2) == 0


def test_label_numbers_are_rejected_so_they_cannot_be_scored_by_mistake():
    with pytest.raises(TypeError):
        count(np.array([0, 2]), mask([0, 1]))


def test_bootstrap_separates_a_real_gain_from_noise():
    rng = np.random.default_rng(1)
    base = rng.uniform(0.3, 0.6, 49)
    gain, low, _ = paired_bootstrap(base, base + rng.normal(0.1, 0.05, 49))
    assert gain == pytest.approx(0.1, abs=0.03)
    assert low > 0

    _, low, high = paired_bootstrap(base, base + rng.normal(0, 0.1, 49))
    assert low < 0 < high


def test_bootstrap_skips_paintings_without_a_score():
    gain, _, _ = paired_bootstrap(np.array([0.1, np.nan, 0.3]), np.array([0.2, 0.9, 0.4]))
    assert gain == pytest.approx(0.1)


def test_panels_of_one_series_count_as_one_pick():
    before, after = np.zeros(12), np.r_[np.full(6, 0.3), np.zeros(6)]
    alone = paired_bootstrap(before, after)
    together = paired_bootstrap(before, after, series=[0] * 6 + list(range(1, 7)))
    assert together[0] == alone[0] == pytest.approx(0.15)
    assert alone[1] > 0 == together[1]  # one lucky series proves nothing
    assert paired_bootstrap(before, after, series=list("abcdefghijkl")) == alone

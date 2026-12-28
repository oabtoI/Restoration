import numpy as np
import pytest

from restoration.marking.spots import Spot

pytest.importorskip("torch", reason="needs the extra packages: pip install -e '.[model]'")

from restoration.detector.speck_test import agreement, grade, ranking, score_at  # noqa: E402


def test_score_is_read_at_the_same_place_when_the_map_is_smaller():
    scores = np.zeros((100, 200), np.float32)
    scores[40, 150] = 0.9
    spot = Spot("1-1", 1, "", "", 0, 0, 320, spot_x=1502, spot_y=402)
    assert score_at(scores, spot, full_size=(2000, 1000)) == pytest.approx(0.9)
    away = Spot("1-2", 1, "", "", 0, 0, 320, spot_x=1560, spot_y=402)
    assert score_at(scores, away, full_size=(2000, 1000)) == 0


def test_ranking():
    is_speck = np.array([True, True, False, False])
    assert ranking(np.array([0.9, 0.8, 0.2, 0.1]), is_speck) == 1
    assert ranking(np.array([0.1, 0.2, 0.8, 0.9]), is_speck) == 0
    assert ranking(np.full(4, 0.5), is_speck) == 0.5


def test_grade_skips_unsure_answers_and_agreement_counts_repeats():
    scores = {f"{p}-{n}": {"x": float(n)} for p in range(5) for n in (1, 2, 3)}
    answers = {i: {"1": "not", "2": "unsure", "3": "speck"}[i[-1]] for i in scores}
    result = grade(scores, answers, samples=50)
    assert (result["specks"], result["look_alikes"], result["unsure"]) == (5, 5, 5)
    assert result["ranking"]["x"] == [1, 1, 1]
    answers |= {"0-1-again": "not", "1-3-again": "not"}
    assert agreement(answers) == (1, 2)

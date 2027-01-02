from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from restoration.second_look.lines import narrow, slanted
from restoration.second_look.model import Trees, might_be_painted, near
from restoration.second_look.strokes import FEATURES, find_strokes
from restoration.splits import read_series

SIDE = 2072


def canvas(height=700, width=SIDE):
    """Quiet grey paint with a little grain."""
    grain = np.random.default_rng(0).normal(0, 2, (height, width, 1))
    return (120 + grain).clip(0, 255).astype(np.uint8).repeat(3, axis=2)


def trees_for(feature, cut):
    """One tree: damage when the feature is at most `cut`."""
    row = [[0, 1, 2]]
    return Trees(
        0.0,
        np.array([[feature, 0, 0]]),
        np.array([[cut, 0, 0]], float),
        np.array([[1, *row[0][1:]]]),
        np.array([[2, *row[0][1:]]]),
        np.array([[0, 5, -5]], float),
    )


def scores_like(found):
    score = np.where(found, 0.9, 0).astype(np.float32)
    return {"missing_paint": score, "thin_lines": score * 0}


def test_only_the_split_is_repaired_and_whatever_stands_out_beside_it():
    image = canvas()
    image[100:600, 1000:1003] = 220  # a split
    cv2.circle(image, (1014, 350), 3, (230, 230, 230), -1)  # a glint close to it
    band = np.zeros(image.shape[:2], bool)
    band[90:610, 980:1024] = True
    sure = narrow(image, band)
    assert sure[150:550, 1000:1003].all()
    assert sure.sum() < band.sum() / 3
    assert sure[350, 1014] and not sure[200, 1014]
    assert not (sure & ~band).any()


def test_a_painted_spear_is_a_question_and_an_upright_split_is_not():
    image = canvas(1400)
    cv2.line(image, (300, 200), (900, 1200), (40, 40, 40), 5)
    cv2.line(image, (1100, 200), (1300, 500), (40, 40, 40), 5)  # a short one, like a scratch
    image[100:1300, 1500:1504] = 40
    found = np.ones(image.shape[:2], bool)
    found[:, 1800:] = False
    ask = slanted(image, found)
    assert ask[700, 600] and ask[450, 450]
    assert not ask[:, 1050:].any() and ask.mean() < 0.02


def test_large_losses_and_marks_with_no_split_are_left_as_they_are():
    image = canvas()
    found = np.zeros(image.shape[:2], bool)
    found[100:400, 300:700] = True
    image[100:400, 300:700] = 230
    image[200:203, 300:700] = 60
    assert np.array_equal(narrow(image, found), found)
    blob = np.zeros_like(found)
    blob[500:530, 1500:1530] = True
    assert np.array_equal(narrow(image, blob), blob)


def test_strokes_are_told_apart_by_what_they_look_like():
    image = canvas()
    image[100:104, 200:500] = 200  # lighter
    image[300:304, 200:500] = 40  # darker
    found = np.zeros(image.shape[:2], bool)
    found[90:114, 190:510] = found[290:314, 190:510] = True
    strokes = find_strokes(image, scores_like(found), found)
    assert strokes.features.shape == (2, FEATURES) and np.isfinite(strokes.features).all()
    # The first feature is 1 for lighter strokes and -1 for darker ones.
    doubt = might_be_painted(trees_for(0, 0), image, scores_like(found), found)
    assert doubt[101, 300] and not doubt[290:314].any()
    assert not (doubt & ~found).any()


def test_a_painting_with_no_strokes_has_no_doubts():
    found = np.zeros((700, SIDE), bool)
    assert not might_be_painted(trees_for(0, 0), canvas(), scores_like(found), found).any()


def test_a_doubt_reaches_only_as_far_as_the_closest_stroke():
    strokes = np.zeros((40, 60), np.int32)
    strokes[:, 10], strokes[:, 20] = 1, 2
    doubt = near(strokes, np.array([True, False]))
    assert doubt[5, 8:14].all() and not doubt[5, 16:].any()


def test_saved_trees_agree_with_scikit_learn():
    pytest.importorskip("sklearn")
    pytest.importorskip("torch")
    from restoration.second_look.train import as_trees, learn

    rng = np.random.default_rng(0)
    features = rng.normal(size=(3000, 4))
    damage = features[:, 0] * features[:, 1] + features[:, 2] > 0
    use = np.ones(3000, bool)
    model = learn([{"features": features, "damage": damage, "area": use * 50, "use": use}])
    expected = model.predict_proba(features)[:, 1]
    assert np.allclose(as_trees(model).damage(features), expected)


def test_thorough_is_held_back_when_it_would_repaint_most_of_the_painting():
    pytest.importorskip("torch")
    from restoration.app.analyse import both_levels

    score = np.zeros((200, 200), np.float32)
    score[20:60, 20:60] = 0.9
    cutoffs = {
        level: {"missing_paint": cut, "thin_lines": 2, "specks": 2}
        for level, cut in (("careful", 0.8), ("thorough", 0.2))
    }
    scores = {"missing_paint": score, "thin_lines": score * 0, "specks": score * 0}
    score[100:150] = 0.5
    levels, held_back = both_levels(scores, cutoffs)
    assert not held_back and len(levels["thorough"].marks) == 2
    score[60:190] = np.maximum(score[60:190], 0.5)
    levels, held_back = both_levels(scores, cutoffs)
    assert held_back and levels["thorough"] is levels["careful"]


def test_looking_again_keeps_every_pixel_in_one_numbered_mark():
    pytest.importorskip("torch")
    from restoration.app.analyse import PAINTED, look_again, separate_marks

    image = canvas()
    image[100:104, 200:500] = 200
    image[300:304, 200:500] = 40
    found = np.zeros(image.shape[:2], bool)
    found[90:114, 190:510] = found[290:314, 190:510] = True
    scores = {**scores_like(found), "specks": np.zeros(found.shape, np.float32)}
    first = separate_marks(scores, dict.fromkeys(scores, 0.5))
    second = look_again(first, image, scores, trees_for(0, 0))
    assert [m.id for m in second.marks] == list(range(1, len(second.marks) + 1))
    assert {m.kind for m in second.marks} == {"missing_paint", PAINTED}
    assert not ((second.map > 0) & (first.map == 0)).any()
    for mark in second.marks:
        assert (second.map == mark.id).sum() == mark.area > 0
    painted = SimpleNamespace(**{m.kind: m.id for m in second.marks}).might_be_painted
    assert second.map[101, 300] == painted
    # Until someone approves it, nothing that might be painted is repaired.
    sure = {m.id for m in second.marks if m.kind != PAINTED}
    assert not second.mask(sure)[101, 300] and second.mask({painted})[101, 300]


def test_panels_of_one_series_are_never_learned_from_and_judged():
    from restoration.second_look.train import share_out

    names = sorted({i for pair in read_series() for i in pair}) + [str(n) for n in range(30)]
    part = dict(zip(names, share_out(names), strict=True))
    assert all(part[a] == part[b] for a, b in read_series())
    assert len(set(part.values())) > 1

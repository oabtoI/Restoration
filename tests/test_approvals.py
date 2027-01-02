from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from restoration.approvals import reviews
from restoration.approvals.describe import NAMES, describe
from restoration.approvals.learn import first_taste, load_taste, save_taste
from restoration.approvals.reviews import NO, NO_ANSWER, YES, Review

RNG = np.random.default_rng(0)


def some_marks(count=400):
    """Marks of which the ones with a high first measurement are real damage."""
    features = RNG.normal(size=(count, len(NAMES)))
    return features, features[:, 0] > 0


def starting_taste():
    features, real = some_marks()
    return first_taste(features, real, np.full(len(real), 1 / len(real)))


def review(features, answers, fingerprint="a" * 64):
    where = np.zeros((300, 400), np.int32)
    where[10:20, 10:20] = 1
    ids = np.arange(len(answers)) + 1
    kinds = np.full(len(answers), "thin_lines")
    clicked = np.ones(len(answers), bool)
    parts = features, kinds, np.array(answers), clicked, ids, where, where > 0, where < 0
    return Review(fingerprint, "a painting.jpg", "careful", *parts)


def test_a_mark_is_described_by_what_is_under_it():
    image = np.full((300, 2072, 3), 120, np.uint8)
    image[100:104, 200:600] = 220
    where = np.zeros(image.shape[:2], np.int32)
    where[100:104, 200:600] = 3
    where[200:240, 1000:1040] = 5
    marks = [
        SimpleNamespace(id=5, kind="missing_paint", confidence=0.9),
        SimpleNamespace(id=3, kind="thin_lines", confidence=0.6),
    ]
    scores = {k: (where > 0).astype(np.float32) for k in ("missing_paint", "thin_lines")}
    plain, line = (
        dict(zip(NAMES, row, strict=True)) for row in describe(image, where, marks, scores)
    )
    assert plain["is missing_paint"] and line["is thin_lines"]
    assert line["lighter or darker"] > 20 and abs(plain["lighter or darker"]) < 1
    assert line["wide or tall"] > 4 and line["thickness"] < plain["thickness"]
    assert plain["size"] == pytest.approx(np.log(1600))


def test_marks_that_vanish_when_the_photo_is_shrunk_are_still_described():
    image = np.full((400, 8000, 3), 120, np.uint8)
    where = np.zeros(image.shape[:2], np.int32)
    where[101, 101], where[102, 102] = 1, 2
    marks = [SimpleNamespace(id=n, kind="specks", confidence=0.5) for n in (1, 2)]
    scores = {k: np.zeros(where.shape, np.float32) for k in ("missing_paint", "thin_lines")}
    assert np.isfinite(describe(image, where, marks, scores)).all()
    assert describe(image, where, [], scores).shape == (0, len(NAMES))


def test_it_learns_from_answers_and_is_unchanged_without_any():
    taste = starting_taste()
    features, real = some_marks()
    assert ((taste.chance(features) > 0.5) == real).mean() > 0.9
    assert taste.after(features[:0], real[:0]) is taste
    # Someone who wants the opposite is followed too.
    turned = taste.after(features[:200], ~real[:200])
    assert ((turned.chance(features[200:]) > 0.5) == real[200:]).mean() < 0.3


def test_one_answer_moves_it_only_a_little():
    taste = starting_taste()
    features, real = some_marks()
    moved = taste.after(features[:1], ~real[:1])
    assert 0 < np.abs(moved.chance(features) - taste.chance(features)).mean() < 0.25


def test_a_saved_taste_is_the_same(tmp_path):
    taste, (features, _) = starting_taste(), some_marks()
    save_taste(tmp_path / "taste.npz", taste)
    assert np.array_equal(
        load_taste(tmp_path / "taste.npz").chance(features), taste.chance(features)
    )


def test_a_review_comes_back_as_it_was_saved_and_replaces_the_one_before(tmp_path):
    photo = np.full((300, 400, 3), 90, np.uint8)
    features, _ = some_marks(3)
    reviews.save_review(review(features, [YES, YES, YES]), photo, tmp_path)
    reviews.save_review(review(features, [YES, NO, NO_ANSWER]), photo, tmp_path)
    (found,) = reviews.read_reviews(tmp_path)
    assert found.answers.tolist() == [1, 0, -1] and found.name == "a painting.jpg"
    assert np.array_equal(found.features, features) and found.where[15, 15] == 1
    assert found.final.dtype == bool and found.final.sum() == 100
    reviews.forget_reviews(tmp_path)
    assert not reviews.read_reviews(tmp_path)


def test_the_test_paintings_are_never_saved(tmp_path):
    import json

    listed = json.loads(reviews.TEST_LIST.read_text(encoding="utf-8"))["paintings"][0]["sha256"]
    with pytest.raises(ValueError, match="testing"):
        reviews.save_review(review(some_marks(1)[0], [YES], listed), np.zeros((9, 9, 3)), tmp_path)
    assert not list(tmp_path.iterdir())


def test_reviews_teach_and_the_open_painting_can_be_left_out():
    taste, (features, real) = starting_taste(), some_marks()
    done = review(features, np.where(real, NO, YES))
    assert reviews.learn_from(taste, [done], but_not=done.fingerprint) is taste
    assert reviews.learn_from(taste, [review(features, [NO_ANSWER] * 400)]) is taste
    learned = reviews.learn_from(taste, [done])
    assert learned.chance(features)[real].mean() < taste.chance(features)[real].mean()


def test_only_approving_does_not_teach_it_to_approve_everything():
    taste, (features, real) = starting_taste(), some_marks()
    seen = real & (RNG.random(400) < 0.6)
    done = [review(features, np.where(seen, YES, NO_ANSWER), str(n) * 64) for n in range(9)]
    assert reviews.learn_from(taste, done).chance(features)[~real].mean() < 0.3


def test_a_click_on_a_big_group_counts_for_less_than_its_marks():
    strength = reviews.spread_out([[1, 2, 3, 4], [5], [6]], {1, 2, 3, 4, 5})
    assert strength == {1: 0.5, 2: 0.5, 3: 0.5, 4: 0.5, 5: 1.0}


def test_suggestions_that_were_only_accepted_teach_less_than_clicks():
    taste, (features, real) = starting_taste(), some_marks()
    own = review(features, np.where(real, NO, YES))
    accepted = replace(own, clicked=~own.clicked)
    moved = [
        np.abs(reviews.learn_from(taste, [r]).weights - taste.weights).sum()
        for r in (accepted, own)
    ]
    assert 0 < moved[0] < moved[1]


def test_damaged_and_older_files_are_skipped(tmp_path):
    (tmp_path / "broken.npz").write_bytes(b"not a file numpy can read")
    (tmp_path / "cut short.npz").write_bytes(b"PK\x03\x04 and nothing else")
    np.savez(tmp_path / "older.npz", names=np.array(NAMES))
    (tmp_path / "empty.npz").write_bytes(b"")
    (tmp_path / "stopped halfway.part").write_bytes(b"a copy of a photo")
    assert reviews.read_reviews(tmp_path) == []
    # They can hold a copy of a photo all the same, so they are forgotten too.
    assert len(reviews.saved_files(tmp_path)) == 5
    reviews.forget_reviews(tmp_path)
    assert not list(tmp_path.iterdir())


def test_nothing_is_saved_if_the_list_of_test_paintings_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(reviews, "TEST_LIST", tmp_path / "not here.json")
    assert reviews.is_test_painting("a" * 64)


def test_a_mark_that_was_trimmed_away_is_not_a_weak_no():
    taste, (features, _) = starting_taste(), some_marks(4)
    with_it = review(features, [YES, NO, YES, reviews.NEITHER])
    without = review(features[:3], [YES, NO, YES])
    learned = [reviews.learn_from(taste, [r]).weights for r in (with_it, without)]
    assert np.allclose(*learned)

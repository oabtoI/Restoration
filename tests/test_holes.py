import cv2
import numpy as np
import pytest

from restoration.style.holes import SENTENCE, fill_and_paint, fill_holes, fill_parts, join, lean


def _average(photo, holes):
    """Stands in for LaMa: the average colour of the paint that it can see."""
    result = photo.copy()
    result[holes] = photo[~holes].mean(axis=0)
    return result


@pytest.fixture
def scene():
    """Dark hair on the left, light background on the right, holes across the edge."""
    photo = np.full((160, 200, 3), 200, np.uint8)
    photo[:, :100] = 30
    holes = np.zeros((160, 200), bool)
    holes[60:100, 70:130] = True
    return photo, holes


def test_paint_outside_the_holes_never_changes(scene):
    photo, holes = scene

    def painter(picture, mask, sentence, look, seed):
        return np.full_like(picture, 90)

    result = fill_holes(photo, holes, _average(photo, holes), painter)
    np.testing.assert_array_equal(result.picture[~holes], photo[~holes])
    assert (result.picture[holes] != photo[holes]).any()


def test_the_painter_starts_from_the_first_fill(scene):
    photo, holes = scene
    seen = []

    def painter(picture, mask, sentence, look, seed):
        seen.append(picture[mask].mean())
        return picture

    first = photo.copy()
    first[holes] = 77
    fill_holes(photo, holes, first, painter)
    assert seen[0] == pytest.approx(77, abs=3)


def test_the_sentence_never_mentions_damage():
    words = ("damage", "missing", "restor", "crack", "canvas", "lost", "worn")
    assert not any(word in SENTENCE.lower() for word in words)


def test_join_takes_the_tone_of_the_paint_around_the_hole():
    ramp = np.linspace(60, 180, 200, dtype=np.float32)
    photo = np.repeat(np.tile(ramp, (160, 1))[..., None], 3, axis=2).astype(np.uint8)
    holes = np.zeros((160, 200), bool)
    cv2.circle(mask := holes.astype(np.uint8), (100, 80), 12, 1, -1)
    holes = mask > 0
    result = join(photo, photo - 25, holes)
    assert np.abs(result.astype(int) - photo)[holes].mean() < 3


def test_each_part_is_filled_from_its_own_paint(scene):
    photo, holes = scene
    hair = np.zeros_like(holes)
    hair[:, :100] = True
    result, filled = fill_parts(photo, holes, [hair, ~hair], _average)
    assert np.abs(result[holes & hair].astype(int) - 30).max() <= 2
    assert np.abs(result[holes & ~hair].astype(int) - 200).max() <= 2
    assert filled[holes].all()


def test_a_part_with_no_paint_left_is_filled_with_the_rest(scene):
    photo, holes = scene
    inside = np.zeros_like(holes)
    inside[70:90, 80:120] = True
    result, filled = fill_parts(photo, holes, [inside], _average)
    assert filled[holes].all()
    np.testing.assert_array_equal(result[~filled], photo[~filled])


def test_only_one_part_is_unlocked_at_a_time(scene):
    photo, holes = scene
    hair = np.zeros_like(holes)
    hair[:, :100] = True
    calls = []

    def painter(picture, mask, sentence, look, seed):
        calls.append(mask.mean())
        return np.where(mask[..., None], 120, picture).astype(np.uint8)

    result = fill_and_paint(photo, holes, [hair, ~hair], _average, painter)
    assert len(calls) == 2
    assert (result.picture[holes] != 0).all()
    np.testing.assert_array_equal(result.picture[~result.guessed], photo[~result.guessed])


def test_lone_specks_never_reach_the_painter(scene):
    photo, _ = scene
    specks = np.zeros(photo.shape[:2], bool)
    specks[10::40, 10::40] = True

    def painter(*_):
        raise AssertionError("LaMa is enough for specks")

    fill_and_paint(photo, specks, [], _average, painter)


def test_colours_are_carried_only_from_the_same_part(scene):
    photo, holes = scene
    hair = np.zeros_like(holes)
    hair[:, :100] = True
    painted = np.full_like(photo, 30)
    result = join(photo, painted, holes & hair, hair & ~holes)
    assert result[holes & hair].max() <= 32


def test_a_loss_that_is_not_chosen_stays_with_lama(scene):
    photo, holes = scene

    def painter(*_):
        raise AssertionError("nothing was chosen")

    result = fill_and_paint(
        photo, holes, [], _average, painter, choose=lambda _, lost: np.zeros_like(lost)
    )
    np.testing.assert_array_equal(result.picture, _average(photo, holes))


def test_broad_tones_lean_towards_the_first_fill_and_shapes_stay(scene):
    photo, holes = scene
    painted, first = np.full_like(photo, 180), np.full_like(photo, 150)
    painted[79:81] = 40  # a thin dark stroke
    result = lean(painted, first, holes)
    assert 155 < result[70, 100, 0] < 176
    assert result[70, 100, 0] - result[80, 100, 0] > 100
    np.testing.assert_array_equal(result[~holes], painted[~holes])


def test_a_colour_the_painting_does_not_have_is_replaced_by_its_own(scene):
    photo, holes = scene
    grey = np.full_like(photo, 150)
    grey[:60] = (70, 90, 160)  # blue, which only one side of the painting may use
    painted = np.where(holes[..., None], np.uint8([220, 130, 120]), grey)
    own = np.zeros_like(holes)
    own[60:] = True
    result = lean(painted, painted, holes, own)[holes].astype(int)
    assert np.ptp(result, axis=1).max() <= 3
    np.testing.assert_array_equal(lean(painted, painted, holes)[~holes], painted[~holes])


def test_the_painter_sees_the_part_that_frame_picks(scene):
    photo, holes = scene
    shares = []

    def painter(picture, mask, sentence, reference, seed):
        shares.append(mask.mean())
        return picture

    whole = slice(0, photo.shape[0]), slice(0, photo.shape[1])
    for frame in (None, lambda picture, lost: whole):
        done = fill_and_paint(photo, holes, [], _average, painter, frame=frame)
        np.testing.assert_array_equal(done.picture[~done.guessed], photo[~done.guessed])
    assert shares[1] < 0.9 * shares[0]  # more of the painting around the same holes


def test_tones_are_not_taken_from_a_first_fill_of_another_shape(scene):
    """LaMa may smear a dark background over a cheek. The cheek must not turn dark or grey."""
    photo, holes = scene
    skin = np.uint8([200, 150, 120])
    painted, first = np.full_like(photo, skin), np.zeros_like(photo)
    result = lean(painted, first, holes)
    assert np.abs(result[holes].astype(int) - skin).max() < 12

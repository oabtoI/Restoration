import numpy as np
import pytest

from restoration.cracks.practice import (
    CRACK,
    SIDE,
    STROKE,
    crackle,
    practice_picture,
    split,
    stroke,
)


def test_lines_are_thin_and_stay_between_nothing_and_solid():
    for draw in (crackle, split, stroke):
        drawn = [draw(np.random.default_rng(n)) for n in range(6)]
        assert all(d.shape == (SIDE, SIDE) and 0 <= d.min() and d.max() <= 1 for d in drawn)
        assert any(d.any() for d in drawn)


def test_answers_are_written_where_lines_were_drawn():
    paintings = [np.full((400, 500, 3), 128, np.uint8)]
    made = [practice_picture(np.random.default_rng(n), paintings) for n in range(12)]
    assert {CRACK, STROKE} <= {kind for _, answer in made for kind in np.unique(answer)}
    for picture, answer in made:
        assert picture.shape == (SIDE, SIDE, 3) and picture.dtype == np.uint8
        if not answer.any():
            continue
        changed = np.abs(picture.astype(int) - 128).mean(-1)
        assert changed[answer > 0].mean() > changed[answer == 0].mean()


def test_one_short_training_run_gives_a_model_that_can_search_a_photo(tmp_path):
    torch = pytest.importorskip("torch")
    from restoration.cracks.model import CrackNet, find_cracks, train

    paintings = [np.full((400, 500, 3), 128, np.uint8)]
    made = [practice_picture(np.random.default_rng(n), paintings) for n in range(4)]
    for name, arrays in zip("xy", zip(*made, strict=True), strict=True):
        np.save(tmp_path / f"train-{name}.npy", np.stack(arrays))
    model = CrackNet()
    model.load_state_dict(torch.load(train(0, 2, 2, tmp_path)))
    photo = np.random.default_rng(0).integers(0, 255, (130, 97, 3), np.uint8)
    found = find_cracks([model.eval()], photo)
    assert found.shape == (130, 97) and 0 <= found.min() and found.max() <= 1


def test_a_faint_crack_needs_a_second_opinion_only_where_marks_crowd_together():
    pytest.importorskip("torch")
    from restoration.app.analyse import separate_marks

    score = np.zeros((600, 800), np.float32)
    score[100:500, 100:400] = 0.4  # a whole cracked area
    score[300:304, 100:400] = 0.9  # with one clear crack in it
    score[100:500, 650:654] = 0.4  # and one faint crack by itself
    scores = {"missing_paint": score * 0, "thin_lines": score, "specks": score * 0}
    cutoffs = {"missing_paint": 0.5, "thin_lines": 0.2, "specks": 0.5, "clear_lines": 0.8}
    agrees = np.zeros(score.shape, bool)
    agrees[200:204, 100:400] = True
    assert separate_marks(scores, cutoffs).map[250, 250]
    where = separate_marks(scores, cutoffs, agrees).map
    assert not where[250, 250]
    assert where[202, 250] and where[302, 250] and where[300, 652]


def test_wide_bands_along_many_cracks_need_no_second_opinion():
    pytest.importorskip("torch")
    from restoration.cracks.model import crowded

    bands = np.zeros((1200, 2072), bool)
    for left in range(0, 2072, 60):
        bands[:, left : left + 30] = True
    assert not crowded(bands).any()
    slab = bands.copy()
    slab[400:700, 800:1200] = True
    assert crowded(slab)[550, 1000] and not crowded(slab)[550, 100]

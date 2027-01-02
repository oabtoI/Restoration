import json

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="needs the extra packages: pip install -e '.[model]'")

from restoration.baselines.evaluate import BINS, tally, to_bins  # noqa: E402
from restoration.baselines.unusualness import PATCH  # noqa: E402
from restoration.detector import healthy, train  # noqa: E402
from restoration.detector.evaluate import choose_cutoff, sensitive_cutoff  # noqa: E402
from restoration.detector.fake_specks import add_specks  # noqa: E402
from restoration.detector.healthy import donor_fold, paste_damage  # noqa: E402
from restoration.detector.model import FEATURES, NETWORKS, OUTPUTS, damage_loss  # noqa: E402
from restoration.detector.prepare import Prepared  # noqa: E402
from restoration.detector.train import (  # noqa: E402
    CROP,
    Crops,
    fit,
    make_batch,
    predict,
    roles,
    targets,
)
from restoration.labels import BACKGROUND  # noqa: E402
from restoration.splits import SPLIT_PATH  # noqa: E402

ROWS, COLS = 21, 25


def painting(seed: int = 0) -> Prepared:
    """Damage is a bright square, and the features say which patches it covers."""
    rng = np.random.default_rng(seed)
    image = rng.integers(90, 110, (ROWS * PATCH, COLS * PATCH, 3), np.uint8)
    labels = np.zeros(image.shape[:2], np.uint8)
    top, left = rng.integers(2, 10, 2) * PATCH
    labels[top : top + 5 * PATCH, left : left + 5 * PATCH] = 2
    image[labels == 2] = 230
    features = rng.normal(size=(ROWS, COLS, FEATURES)).astype(np.float16)
    features[..., :20] += 4 * (labels[::PATCH, ::PATCH, None] == 2)
    return Prepared(image, labels, features)


@pytest.mark.parametrize("fold", range(5))
def test_test_paintings_are_never_used_for_training_or_cutoffs(fold):
    folds = json.loads(SPLIT_PATH.read_text())["folds"]
    train, tune, test = (set(ids) for ids in roles(folds, fold))
    assert not train & tune and not train & test and not tune & test
    assert train | tune | test == {i for ids in folds for i in ids}


@pytest.mark.parametrize("name", NETWORKS)
@pytest.mark.parametrize(("rows", "cols"), [(18, 18), (19, 23)])
def test_map_has_one_value_per_pixel_for_any_shape(name, rows, cols):
    image = torch.zeros(1, 3, rows * PATCH, cols * PATCH)
    logits = NETWORKS[name]().eval()(image, torch.zeros(1, FEATURES, rows, cols))
    assert logits.shape == (1, len(OUTPUTS), rows * PATCH, cols * PATCH)


def test_targets_skip_the_background_and_ungrouped_damage():
    truth, scored = targets(np.array([[0, 2, 9, 6, 12, BACKGROUND]], np.uint8))
    assert truth[:, 0].tolist() == [
        [0, 1, 1, 1, 1, 0],  # any damage
        [0, 1, 0, 0, 0, 0],  # missing paint
        [0, 0, 1, 0, 0, 0],  # thin lines
        [0, 0, 0, 1, 0, 0],  # surface marks
    ]
    assert scored[0, 0].tolist() == [1, 1, 1, 1, 1, 0]
    assert scored[1:, 0].tolist() == [[1, 1, 1, 1, 0, 0]] * 3


def test_well_kept_paintings_only_teach_about_missing_paint():
    _, scored = targets(np.array([[0, 1, BACKGROUND]], np.uint8), only_missing_paint=True)
    assert scored[OUTPUTS.index("missing_paint"), 0].tolist() == [1, 1, 0]
    assert scored.sum() == 2


def test_copied_damage_is_marked_exactly_where_it_was_pasted():
    plain = np.full((600, 500, 3), 60, np.uint8)
    pasted, marked = paste_damage(plain, [painting(0)], np.random.default_rng(0))
    changed = (pasted != plain).any(axis=2)
    assert marked.any() and changed[marked].mean() > 0.95
    away = ~cv2.dilate(marked.astype(np.uint8), np.ones((9, 9))).astype(bool)
    assert not changed[away].any()
    assert (plain == 60).all()


def test_copied_damage_comes_from_every_fold_and_some_paintings_stay_clean():
    folds = [donor_fold("train", n) for n in range(60)]
    assert set(folds) == {None, 0, 1, 2, 3, 4}
    assert None not in [donor_fold("test", n) for n in range(60)]


def test_loss_ignores_pixels_that_are_not_scored():
    truth = torch.zeros(1, 4, 8, 8)
    scored = torch.ones_like(truth)
    scored[..., :4] = 0
    logits = torch.full_like(truth, -20.0)
    calm = damage_loss(logits, truth, scored)
    logits[..., :4] = 20.0
    assert damage_loss(logits, truth, scored) == pytest.approx(calm.item())


def test_crops_keep_picture_labels_and_features_lined_up():
    crops = Crops([painting(0), painting(1)], seed=0)
    image, features, truth, _ = make_batch([(crops, 16)])
    assert image.shape == (16, 3, CROP * PATCH, CROP * PATCH)
    damaged = truth[:, 1] == 1
    assert damaged.any()
    assert image[:, 0][damaged].min() > image[:, 0][~damaged].max()
    patches = damaged[:, ::PATCH, ::PATCH]
    signal = features[:, :20].mean(1)
    assert signal[patches].min() > signal[~patches].max()


def test_fake_specks_change_only_marked_places_and_can_be_left_out():
    image = np.full((252, 252, 3), 0.4, np.float32)
    drawn, marked = add_specks(image, np.random.default_rng(0), chance=1)
    assert 0 < marked.mean() < 0.2
    change = np.abs(drawn - image).max(axis=2)
    assert np.median(change[marked]) > 0.1
    assert change[~marked].max() < 0.2  # only the soft edge of a speck
    assert (image == 0.4).all()  # the original is not touched
    same, nothing = add_specks(image, np.random.default_rng(0), chance=0)
    assert (same == image).all() and not nothing.any()


def test_crops_label_fake_specks_as_surface_marks_but_keep_real_damage():
    clean = make_batch([(Crops([painting(0)], seed=0), 16)])[2]
    truth = make_batch([(Crops([painting(0)], seed=0, fake_specks=True), 16)])[2]
    assert clean[:, 3].sum() == 0
    assert truth[:, 3].sum() > 0
    assert not ((truth[:, 1] == 1) & (truth[:, 3] == 1)).any()


@pytest.mark.parametrize("name", NETWORKS)
def test_network_learns_an_easy_case(name):
    model = fit(name, [painting(n) for n in range(3)], steps=60, seed=0)
    unseen = painting(9)
    chance = predict(model, unseen)["missing_paint"]
    assert chance.shape == unseen.labels.shape
    assert chance[unseen.labels == 2].mean() > chance[unseen.labels == 0].mean() + 0.2


def test_cutoff_falls_back_to_one_half_without_examples():
    clean = np.zeros((10, 10), np.uint8)
    table = tally(to_bins(np.full((10, 10), 0.3, np.float32), clean.shape), clean)
    assert choose_cutoff([table], "surface_marks") == BINS // 2


def test_the_sensitive_cutoff_accepts_more_false_alarms_to_miss_less():
    table = np.zeros((16, BINS), np.int64)
    table[1, 400], table[1, 100] = 50, 50  # half of the damage has a low score
    table[0, 0], table[0, 100] = 1000, 120  # and so does some healthy paint
    usual, sensitive = (f([table], "missing_paint") for f in (choose_cutoff, sensitive_cutoff))
    assert 100 < usual <= 400
    assert 0 < sensitive <= 100


def test_a_run_remembers_its_network_and_refuses_another(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "RUNS_DIR", tmp_path)
    train.describe_run(tmp_path / "mine", "patch_head", None)
    model = NETWORKS["patch_head"]()
    torch.save(model.state_dict(), tmp_path / "mine" / "fold0.pt")
    assert [type(m) for m in train.load_run("mine")] == [type(model)]
    with pytest.raises(ValueError, match="another kind"):
        train.describe_run(tmp_path / "mine", "detail_net", None)
    with pytest.raises(FileNotFoundError, match="no trained models"):
        train.load_run("detail_net")
    train.describe_run(tmp_path / "adapted", "patch_head", tmp_path / "studied.pt")
    with pytest.raises(ValueError, match="another DINOv2"):
        train.load_run("adapted")


def test_copied_damage_is_only_trusted_if_its_donors_are_known(tmp_path, monkeypatch):
    monkeypatch.setattr(healthy, "FOLDER", tmp_path)
    monkeypatch.setattr(healthy, "read_healthy", lambda number, patched: (number, patched))
    with pytest.raises(FileNotFoundError, match="may come from test paintings"):
        healthy.healthy_for_training([0, 1, 2])
    folds = json.loads(SPLIT_PATH.read_text())["folds"]
    numbers = json.loads(healthy.LIST_PATH.read_text())["train"]
    for number in numbers:  # as if the list had another order when these were made
        healthy._donors_path(number).write_text(json.dumps(folds[3]))
    assert not any(patched for _, patched in healthy.healthy_for_training([0, 1, 2]))
    assert any(patched for _, patched in healthy.healthy_for_training([1, 2, 3]))

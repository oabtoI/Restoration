import json

import numpy as np
import pytest
from PIL import Image

from restoration.style.finish import finish, keep_light, match_detail
from restoration.style.hairline import soften
from restoration.style.rebuild import LABEL, Rebuilt, clean_square, rebuild, save, window


def noisy(shape=(200, 160), seed=0):
    return np.random.default_rng(seed).integers(60, 200, (*shape, 3)).astype(np.uint8)


def box(shape, top, bottom, left, right):
    mask = np.zeros(shape, bool)
    mask[top:bottom, left:right] = True
    return mask


class FakePainter:
    """Repaints everything, even what it was told to leave alone, as the real model can."""

    def __call__(self, image, mask, sentence, reference, seed):
        assert image.shape[:2] == mask.shape and mask.any()
        assert image.shape[0] % 16 == 0 and image.shape[1] % 16 == 0
        self.seen, self.sentence, self.reference = image, sentence, reference
        return np.full_like(image, 90)


@pytest.mark.parametrize("area", [(0, 30, 0, 40), (50, 130, 60, 90), (190, 200, 150, 160)])
def test_only_the_approved_area_changes(area):
    photo = noisy()
    mask = box(photo.shape[:2], *area)
    before = photo.copy()
    result = rebuild(photo, mask, ~mask, "hair", FakePainter())
    assert np.array_equal(result.picture[~mask], photo[~mask])
    assert (result.picture[mask] != photo[mask]).any()
    assert np.array_equal(photo, before)


def test_the_whole_area_is_labelled_a_guess():
    photo = noisy()
    mask = box(photo.shape[:2], 50, 130, 60, 90)
    assert np.array_equal(rebuild(photo, mask, ~mask, "hair", FakePainter()).guessed, mask)


def test_nothing_approved_never_calls_the_model():
    photo = noisy()
    nothing = np.zeros(photo.shape[:2], bool)
    result = rebuild(photo, nothing, ~nothing, "hair", None)
    assert np.array_equal(result.picture, photo) and not result.guessed.any()


def test_masks_must_fit_the_photo():
    photo, wrong = noisy(), np.ones((10, 10), bool)
    with pytest.raises(ValueError, match="mask"):
        rebuild(photo, wrong, wrong, "hair", FakePainter())


def test_the_model_sees_painting_around_the_area():
    mask = box((400, 400), 100, 200, 150, 300)
    rows, columns = window(mask)
    assert rows.start < 100 and rows.stop > 200 and columns.start < 150 and columns.stop > 300
    assert window(np.ones((50, 60), bool)) == (slice(0, 50), slice(0, 60))


def test_the_reference_is_only_clean_paint():
    photo = noisy((300, 300))
    healthy = box((300, 300), 100, 260, 20, 180)
    photo[~healthy] = 255  # noisy() never makes a colour this pale
    square = clean_square(photo, healthy)
    assert square.shape == (512, 512, 3)
    assert (square == 255).mean() < 0.01
    assert clean_square(photo, box((300, 300), 0, 20, 0, 20)) is None


def test_the_sentence_mentions_the_second_picture_only_if_there_is_one():
    photo, painter = noisy(), FakePainter()
    mask = box(photo.shape[:2], 50, 130, 60, 90)
    rebuild(photo, mask, ~mask, "hair", painter, use_reference=True)
    assert painter.reference is not None and "second picture" in painter.sentence
    rebuild(photo, mask, np.zeros_like(mask), "hair", painter, use_reference=True)
    assert painter.reference is None and "second picture" not in painter.sentence


def test_broad_light_follows_the_old_paint():
    mask = box((200, 200), 20, 180, 20, 180)
    old = np.tile(np.linspace(20, 60, 200, dtype=np.float32), (200, 1))
    kept = keep_light(old[:, ::-1].copy(), old, mask, 1.0)
    assert np.corrcoef(kept[mask], old[mask])[0, 1] > 0.95
    assert np.array_equal(keep_light(old, old[:, ::-1], mask, 0.0), old)


def test_detail_is_calmed_to_the_level_of_healthy_paint():
    rng = np.random.default_rng(0)
    mask = box((200, 200), 0, 200, 0, 100)
    old = 50 + rng.normal(0, 2, (200, 200)).astype(np.float32)
    sharp = 50 + rng.normal(0, 12, (200, 200)).astype(np.float32)
    calmed = match_detail(sharp, old, mask, ~mask)
    assert 1 < calmed[mask].std() < 3.5
    flat = np.full((200, 200), 50, np.float32)
    assert match_detail(flat, old, mask, ~mask)[mask].std() > 1  # and grain is added


def test_an_empty_area_is_left_alone():
    photo = noisy()
    nothing = np.zeros(photo.shape[:2], bool)
    assert np.array_equal(finish(noisy(seed=1), photo, nothing, ~nothing), photo)


def test_the_saved_file_says_it_is_a_guess(tmp_path):
    photo, mask = noisy(), box((200, 160), 0, 50, 0, 50)
    save(Rebuilt(photo, mask), tmp_path / "hair.png", {"seed": 3})
    saved = Image.open(tmp_path / "hair.png")
    assert saved.text["Comment"] == LABEL
    assert json.loads(saved.text["Restoration"])["seed"] == 3
    guessed = np.asarray(Image.open(tmp_path / "hair-guessed.png"))
    assert np.array_equal(guessed > 0, mask)


def test_the_hairline_changes_only_its_strip_and_counts_as_a_guess():
    photo = noisy()
    hair = box(photo.shape[:2], 0, 60, 0, 160)
    strip = box(photo.shape[:2], 45, 75, 20, 140)
    result = soften(Rebuilt(photo, hair), strip, FakePainter())
    assert np.array_equal(result.picture[~strip], photo[~strip])
    assert not np.array_equal(result.picture[strip], photo[strip])
    assert np.array_equal(result.guessed, hair | strip)


def test_the_hairline_keeps_the_step_from_dark_hair_to_pale_skin():
    photo = np.full((200, 200, 3), 200, np.uint8)
    photo[:100] = 30
    strip = box((200, 200), 80, 120, 20, 180)
    same = soften(Rebuilt(photo, strip), strip, lambda image, *rest: image).picture
    assert same[90, 100, 0] < 45 and same[110, 100, 0] > 185


def test_a_tiny_mark_on_a_big_photo_still_reaches_the_model():
    photo = noisy((1200, 1200))
    mask = np.zeros(photo.shape[:2], bool)
    mask[100:1100, 100] = mask[100, 100:1100] = mask[901, 733] = True
    seen = []

    def painter(image, small, sentence, reference, seed):
        seen.append(small)
        return image

    rebuild(photo, mask, ~mask, "hair", painter, side=256)
    rows, cols = np.nonzero(seen[0])
    assert ((rows > 100) & (cols > 100)).any()  # the single pixel

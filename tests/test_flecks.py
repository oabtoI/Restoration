import cv2
import numpy as np
import pytest

pytest.importorskip("torch", reason="needs the extra packages: pip install -e '.[model]'")

from restoration.app.analyse import Mark, Marks, ask_if_bare  # noqa: E402
from restoration.app.groups import group_marks  # noqa: E402
from restoration.second_look.flecks import find_spots, worth_asking  # noqa: E402

SIDE = 2072  # the size that spots are measured at, so nothing is resized
AREA = np.zeros((600, SIDE), bool)
AREA[100:500, 200:1200] = True


def paint(spot, band=None):
    image = np.full((*AREA.shape, 3), 130, np.uint8)
    for y in range(110, 490, 16):
        for x in range(210, 1190, 16):
            cv2.circle(image, (x, y), 3, (spot,) * 3, -1)
    if band is not None:
        image[290:312, :] = band
    return image


def test_dark_and_light_spots_are_found_and_the_paint_between_them_is_not():
    for spot in (40, 220):
        image = paint(spot)
        found = find_spots(image).inside(AREA)
        assert found[(image[..., 0] == spot) & AREA].mean() > 0.95
        assert found[(image[..., 0] == 130) & AREA].mean() < 0.15
        assert not found[~AREA].any()


def test_a_broad_painted_band_is_left_alone_even_where_it_was_called_a_crack():
    image = paint(40, band=40)
    crack = np.zeros(AREA.shape, bool)
    crack[285:317, 150:1250] = True
    marks = [
        Mark(1, "missing_paint", 1.0, (200, 100, 1000, 400), 0, ask=True),
        Mark(2, "thin_lines", 1.0, (150, 285, 1100, 32), 0),
    ]
    found = Marks(marks, np.where(crack, 2, AREA.astype(np.int32)))
    spots = find_spots(image)
    sound = found.still_painted({1}, spots)
    assert sound[295:307, 200:1200].all()
    assert not sound[295:307, 1240].any()  # too far from the area to be part of the answer
    assert not found.still_painted(set(), spots).any()


def test_only_large_spotted_areas_of_missing_paint_get_the_question():
    spots = find_spots(paint(40))
    small = np.zeros_like(AREA)
    small[100:180, 200:280] = True
    assert worth_asking(spots, AREA)
    assert not worth_asking(spots, small)
    assert not worth_asking(find_spots(np.full((*AREA.shape, 3), 130, np.uint8)), AREA)

    where = np.zeros(AREA.shape, np.int32)
    where[100:500, 200:1200], where[510:550, 200:400], where[555:600, 200:1200] = 1, 2, 3
    marks = [
        Mark(1, "missing_paint", 1.0, (200, 100, 1000, 400), 400_000),
        Mark(2, "missing_paint", 1.0, (200, 510, 200, 40), 8_000),
        Mark(3, "thin_lines", 1.0, (200, 555, 1000, 45), 45_000),
    ]
    found = ask_if_bare(Marks(marks, where), spots)
    assert [m.id for m in found.marks if m.ask] == [1]
    assert [1] in [g.marks for g in group_marks(found)]  # never mixed with marks without a question

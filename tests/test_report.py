import hashlib
import io

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("torch", reason="needs the extra packages: pip install -e '.[model]'")

from restoration.app.analyse import FADED, Mark, Marks  # noqa: E402
from restoration.app.report import (  # noqa: E402
    COLOURS,
    Decision,
    Original,
    change_map,
    percent,
    report,
    shares,
)
from restoration.repair.record import GUESSED, RECOVERED, How, recorded  # noqa: E402
from restoration.varnish.colour import NO_VARNISH, Varnish  # noqa: E402

ORIGINAL = Original("<b>gran & co</b>.jpg", (400, 200), "abc123")


def photo():
    return np.random.default_rng(0).integers(20, 230, (100, 200, 3)).astype(np.uint8)


def decision():
    """A faded patch that was approved, with a crack on it that wasn't, and a speck elsewhere."""
    where, patches = np.zeros((2, 100, 200), np.int32)
    patches[10:30, 10:60] = 3
    where[:] = patches
    where[20, 10:60] = 1
    where[80:82, 100:102] = 2
    marks = [
        Mark(1, "thin_lines", 0.5, (10, 20, 50, 1), 50),
        Mark(2, "specks", 0.6, (100, 80, 2, 2), 4),
        Mark(3, FADED, 0.9, (10, 10, 50, 20), 1000),
    ]
    how = np.where(patches > 0, How.HAZE_LIFTED, How.UNTOUCHED)
    how[10:30, 40:60] = How.FILLED
    by_hand = np.zeros((100, 200), bool)
    by_hand[90, :20] = True
    how[by_hand] = How.FILLED
    repair = recorded(photo(), photo() + np.uint8(9), how)
    return Decision("careful", Marks(marks, where, patches), frozenset({3}), by_hand, repair)


def test_the_change_map_marks_exactly_the_pixels_that_changed():
    d = decision()
    picture = change_map(photo(), d.repair)
    assert picture.shape[0] > 100 and picture.shape[1] == 200  # a key is added underneath
    painting = picture[:100]
    blue = (painting == COLOURS[RECOVERED]).all(axis=2)
    orange = (painting == COLOURS[GUESSED]).all(axis=2)
    assert np.array_equal(blue | orange, (d.repair.picture != photo()).any(axis=2))
    assert blue.sum() == 600 and orange.sum() == 420
    assert shares(d.repair) == pytest.approx({"same": 0.949, "recovered": 0.03, "guessed": 0.021})


def test_the_report_says_what_was_approved_and_what_was_guessed():
    page = report(photo(), ORIGINAL, decision(), NO_VARNISH, 0)
    assert "<td>Faded patches</td><td>1</td><td>1</td><td>0</td>" in page
    assert "<td>Specks</td><td>1</td><td>0</td><td>1</td>" in page
    assert "<td>White haze lifted</td><td>Recovered</td><td>3.0%</td>" in page
    assert "<td>Painted in</td><td>Guessed</td><td>2.1%</td>" in page
    assert "<td>Approved</td><td>60.0%</td><td>40.0%</td>" in page
    # The crack wasn't approved, but it changed along with the patch under it. Say so.
    assert "Not approved, but part of it lies in another approved area</td><td>60.0%</td>" in page
    assert "<td>Not approved</td><td>0%</td><td>0%</td>" in page
    assert "Added by hand: 0.1% of the photo" in page
    assert "shrunk to 200 x 100" in page and "abc123" in page
    assert "Left as it was" in page and page.count("data:image/jpeg") == 4


def test_a_file_name_cannot_add_code_to_the_report():
    page = report(photo(), ORIGINAL, None, NO_VARNISH, 0)
    assert "<b>gran" not in page and "&lt;b&gt;gran &amp; co" in page
    assert "No damage was repaired" in page


def test_the_report_says_when_yellowing_was_removed():
    page = report(photo(), ORIGINAL, decision(), Varnish(0.8), 0.6)
    assert "changed the colours of the whole picture" in page and "at 60%" in page


def test_the_original_file_is_identified():
    side_on = Image.new("RGB", (300, 200))
    exif = side_on.getexif()
    exif[0x0112] = 6
    buffer = io.BytesIO()
    side_on.save(buffer, "JPEG", exif=exif)
    original = Original.of(buffer.getvalue(), "a.jpg")
    assert original.size == (200, 300)
    assert original.fingerprint == hashlib.sha256(buffer.getvalue()).hexdigest()


def test_small_shares_are_never_rounded_to_nothing():
    texts = [percent(s) for s in (0, 0.0004, 0.123, 0.9996, 1)]
    assert texts == ["0%", "under 0.1%", "12.3%", "over 99.9%", "100%"]

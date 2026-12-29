import io
import json
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("torch", reason="needs the extra packages: pip install -e '.[model]'")

from restoration.app import server as app  # noqa: E402
from restoration.app.analyse import (  # noqa: E402
    LEVELS,
    Analysis,
    Wear,
    add_faded,
    add_worn,
    separate_marks,
)
from restoration.repair import restore  # noqa: E402
from restoration.repair.record import GUESSED  # noqa: E402
from restoration.varnish.colour import Varnish, remove_varnish  # noqa: E402

CUTOFFS = {"missing_paint": 0.5, "thin_lines": 0.5, "specks": 0.5}
VARNISH = Varnish(0.8, haze=0.01)
WORN = np.zeros((200, 240), np.float32)
WORN[110:145, 60:200] = 0.6


def score_maps():
    scores = {kind: np.zeros((200, 240), np.float32) for kind in CUTOFFS}
    scores["missing_paint"][20:60, 30:80] = 0.9
    scores["thin_lines"][100:104, 10:200] = 0.7
    scores["thin_lines"][30:34, 40:100] = 0.7  # runs into the missing paint
    scores["specks"][150:153, 150:153] = 0.6
    scores["specks"][180, 20] = 0.99  # one pixel is too small to count
    return scores


def test_marks_are_separate_and_never_share_a_pixel():
    found = separate_marks(score_maps(), CUTOFFS)
    marks, where = found.marks, found.map
    assert [m.kind for m in marks] == ["missing_paint", "thin_lines", "thin_lines", "specks"]
    assert set(np.unique(where)) == {0, 1, 2, 3, 4}
    for mark in marks:
        assert (where == mark.id).sum() == mark.area
        left, top, width, height = mark.box
        assert (where[top : top + height, left : left + width] == mark.id).sum() == mark.area
    assert where[40, 50] == 1 and marks[0].confidence == pytest.approx(0.9)


def test_only_approved_marks_are_in_the_mask():
    found = separate_marks(score_maps(), CUTOFFS)
    assert not found.mask(set()).any()
    assert np.array_equal(found.mask({1, 999}), found.map == 1)


def test_small_marks_survive_being_shrunk_for_the_screen():
    where = np.zeros((3200, 2400), np.int32)
    where[1001, 777] = 70_000
    colours = np.asarray(Image.open(io.BytesIO(app.map_for_screen(where)))).astype(int)
    assert colours.shape == (1600, 1200, 3)
    numbers = colours @ [1, 256, 65536]
    assert set(np.unique(numbers)) == {0, 70_000}


def with_patch():
    strength = np.zeros((200, 240), np.float32)
    strength[90:140, 50:120] = 0.6  # the crack in rows 98 to 105 runs across it
    strength[5:15, 200:230] = 0.2  # too faint
    return add_faded(separate_marks(score_maps(), CUTOFFS), strength, 0.4)


def test_a_faded_patch_reaches_under_the_cracks_on_it():
    found = with_patch()
    assert [m.kind for m in found.marks][-1] == "faded_patches" and len(found.marks) == 5
    assert found.marks[-1].box == (50, 90, 70, 50) and found.marks[-1].area == 3500
    assert found.map[101, 80] not in (0, 5) and found.map[130, 80] == 5
    assert found.faded({5})[90:140, 50:120].all() and found.faded({5}).sum() == 3500
    assert not found.mask({5}).any() and not found.faded({1, 2, 3, 4}).any()


def test_a_thin_crack_on_a_faded_patch_still_shows_on_screen():
    where, patches = np.zeros((2, 3200, 2400), np.int32)
    patches[1000:1100, 700:900] = 9
    where[:] = patches
    where[1001, 777] = 3
    colours = np.asarray(Image.open(io.BytesIO(app.map_for_screen(where, where == patches))))
    assert colours[500, 388, 0] == 3 and colours[510, 388, 0] == 9


def test_scattered_wear_in_one_area_is_one_mark_under_the_others():
    strength = np.zeros((200, 240), np.float32)
    strength[90:140, 50:100] = strength[90:140, 130:150] = 0.6  # two pieces of the left area
    strength[90:140, 170:200] = 0.6  # the right area
    strength[5:8, 200:203] = 0.9  # too small to offer
    areas = np.zeros((200, 240), np.int32)
    areas[:, 160:], areas[:20] = 1, 2
    found = add_worn(with_patch(), strength, areas, 0.4)
    assert [m.kind for m in found.marks][-2:] == ["worn_paint"] * 2 and len(found.marks) == 7
    left = found.worn_paint({6})
    assert left[90:140, 50:100].all() and left[90:140, 130:150].all() and left.sum() == 3500
    assert not found.mask({6, 7}).any() and not found.faded({6, 7}).any()
    assert found.map[101, 80] not in (0, 6) and found.map[130, 140] == 6
    assert "Suggestion" not in found.marks[-2].note
    strength[60:, :160] = 0.6
    note = add_worn(with_patch(), strength, areas, 0.4, behind=0).marks[-2].note
    assert "the background" in note and "Suggestion" in note
    assert found.background()[130, 140] and not found.background()[101, 80]


@pytest.fixture
def client(monkeypatch):
    def pretend_analysis(photo, say):
        fewer = {**CUTOFFS, "thin_lines": 0.8}
        cutoffs = dict(zip(LEVELS, (fewer, CUTOFFS), strict=True))
        levels = {name: separate_marks(score_maps(), c) for name, c in cutoffs.items()}
        levels["thorough"] = add_worn(levels["thorough"], WORN, np.zeros((200, 240)), 0.4)
        return Analysis(levels, VARNISH, wear=Wear(WORN, np.ones((20, 24, 8), np.float32)))

    def pretend_fill(image, mask, progress):
        result = image.copy()
        result[mask] = 7
        return result

    monkeypatch.setattr(app, "analyse", pretend_analysis)
    monkeypatch.setattr(restore, "fill", pretend_fill)
    server = app.make_server(0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    address = f"http://127.0.0.1:{server.server_address[1]}"

    def ask(path, body=None, **headers):
        request = urllib.request.Request(address + path, data=body, headers=headers)
        with urllib.request.urlopen(request) as response:
            answer = response.read()
        while body is not None and json.loads(ask("/status"))["busy"]:
            time.sleep(0.01)
        return answer

    yield ask
    server.shutdown()
    server.server_close()


def png(image):
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, "PNG")
    return buffer.getvalue()


def photo():
    return np.random.default_rng(0).integers(20, 250, (200, 240, 3)).astype(np.uint8)


def test_only_what_was_approved_changes_from_start_to_finish(client):
    client("/photo", png(photo()), **{"X-File-Name": "grandma%20%C3%A9.png"})
    assert len(json.loads(client("/marks?level=careful"))["marks"]) == 2
    assert len(json.loads(client("/marks?level=thorough"))["marks"]) == 5
    # Before anything is approved, the saved picture is the photo itself.
    assert np.array_equal(np.asarray(Image.open(io.BytesIO(client("/download")))), photo())

    painted = [190 * 240 + 100, 10]  # ten pixels in row 190, painted on by hand
    client("/repair", json.dumps({"level": "thorough", "approved": [1], "added": painted}).encode())
    result = np.asarray(Image.open(io.BytesIO(client("/download?strength=0"))))
    changed = (result != photo()).any(axis=2)
    expected = separate_marks(score_maps(), CUTOFFS).map == 1
    expected[190, 100:110] = True
    assert np.array_equal(changed, expected)

    changes = np.asarray(Image.open(io.BytesIO(client("/changes"))))[..., 0]
    assert np.array_equal(changes == GUESSED, expected) and set(np.unique(changes)) == {0, GUESSED}
    assert json.loads(client("/shares"))["guessed"] == pytest.approx(expected.mean())
    assert Image.open(io.BytesIO(client("/change-map"))).width == 240
    assert "grandma é.png" in client("/report").decode()
    # Opening another photo clears the last repair, so its report can't be saved by mistake.
    client("/photo", png(photo()))
    with pytest.raises(urllib.error.HTTPError):
        client("/change-map")


def test_worn_paint_changes_only_where_it_was_approved(client):
    client("/photo", png(photo()))
    wanted = {"level": "thorough", "approved": [1, 5], "amount": 1.5}
    client("/repair", json.dumps(wanted).encode())
    assert json.loads(client("/status"))["error"] == ""
    result = np.asarray(Image.open(io.BytesIO(client("/download?strength=0"))))
    changed = (result != photo()).any(axis=2)
    hole = separate_marks(score_maps(), CUTOFFS).map == 1
    assert changed[hole].all() and changed[WORN > 0].mean() > 0.8
    assert not changed[~hole & (WORN == 0)].any()


def test_varnish_on_screen_matches_the_saved_picture(client):
    client("/photo", png(photo()))
    curves = np.array(json.loads(client("/curves?strength=0.6")))
    on_screen = np.stack([curves[c][photo()[..., c]] for c in range(3)], axis=-1)
    saved = np.asarray(Image.open(io.BytesIO(client("/download?strength=0.6"))))
    assert np.array_equal(on_screen, saved)
    assert np.array_equal(saved, remove_varnish(photo(), VARNISH, 0.6))


def test_other_websites_and_bad_requests_are_refused(client):
    for path, body, headers in [
        ("/status", None, {"Origin": "https://example.com"}),
        ("/marks", None, {}),  # no photo yet
        ("/repair", b"{}", {}),
    ]:
        with pytest.raises(urllib.error.HTTPError):
            client(path, body, **headers)
    client("/photo", png(photo()))
    with pytest.raises(urllib.error.HTTPError, match="400"):
        client("/repair", b'{"level": "careful", "approved": [1], "amount": 9}')


def test_a_file_that_is_not_a_photo_leaves_the_open_painting_alone(client):
    client("/photo", png(photo()))
    client("/photo", b"this is not a picture")
    assert "isn't a photo" in json.loads(client("/status"))["error"]
    assert np.array_equal(np.asarray(Image.open(io.BytesIO(client("/download")))), photo())

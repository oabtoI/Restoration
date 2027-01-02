import io
import json
import threading
import time
import urllib.error
import urllib.request

import cv2
import numpy as np
import pytest
from PIL import Image

pytest.importorskip("torch", reason="needs the extra packages: pip install -e '.[model]'")

from restoration.app import rebuild  # noqa: E402
from restoration.app import server as app  # noqa: E402
from restoration.app.analyse import (  # noqa: E402
    LEVELS,
    Analysis,
    Wear,
    add_faded,
    add_worn,
    ask_if_bare,
    describable,
    separate_marks,
)
from restoration.app.groups import group_marks  # noqa: E402
from restoration.approvals import reviews  # noqa: E402
from restoration.approvals.describe import describe  # noqa: E402
from restoration.repair import restore  # noqa: E402
from restoration.repair.record import GUESSED  # noqa: E402
from restoration.second_look.flecks import Spots  # noqa: E402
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
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(reviews, "FOLDER", tmp_path / "approvals")

    def pretend_analysis(photo, say):
        fewer = {**CUTOFFS, "thin_lines": 0.8}
        cutoffs = dict(zip(LEVELS, (fewer, CUTOFFS), strict=True))
        levels = {name: separate_marks(score_maps(), c) for name, c in cutoffs.items()}
        levels = {name: ask_if_bare(found, app.find_spots(photo)) for name, found in levels.items()}
        levels["thorough"] = add_worn(levels["thorough"], WORN, np.zeros((200, 240)), 0.4)
        described = {
            name: describe(photo, found.map, describable(found), score_maps())
            for name, found in levels.items()
        }
        return Analysis(
            levels, VARNISH, described=described, wear=Wear(WORN, np.ones((20, 24, 8), np.float32))
        )

    def pretend_fill(image, mask, progress):
        result = image.copy()
        result[mask] = 7
        return result

    class PretendOutliner:
        def __init__(self, model, image):
            self.image = image

        def outline(self, clicks, size):
            """Squares of three sizes around the first click."""
            y, x = np.mgrid[: size[1], : size[0]]
            away = np.maximum(abs(x - clicks[0][0]), abs(y - clicks[0][1]))
            return [away <= 5, away <= 10, away <= 20], 1

    monkeypatch.setattr(app, "load_sam", lambda: None)
    monkeypatch.setattr(app, "Outliner", PretendOutliner)
    monkeypatch.setattr(app, "analyse", pretend_analysis)
    monkeypatch.setattr(restore, "fill", pretend_fill)
    monkeypatch.setattr(rebuild, "find_faces", lambda picture: [])  # needs a download
    server = app.make_server(0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    address = f"http://127.0.0.1:{server.server_address[1]}"

    def ask(path, body=None, **headers):
        """Like the page, this says which painting it is about."""
        sign = "&" if "?" in path else "?"
        url = f"{address}{path}{sign}painting={ask.painting}"
        request = urllib.request.Request(url, data=body, headers=headers)
        with urllib.request.urlopen(request) as response:
            answer = response.read()
        while body is not None and json.loads(ask("/status"))["busy"]:
            time.sleep(0.01)
        if path == "/photo" and not json.loads(ask("/status"))["error"]:
            ask.painting = json.loads(answer)["painting"]
        return answer

    ask.address, ask.painting = address, ""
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


def test_what_was_trimmed_from_a_mark_stays_as_it_was(client):
    client("/photo", png(photo()))
    mark = separate_marks(score_maps(), CUTOFFS).map == 1
    row = int(np.flatnonzero(mark.any(axis=1))[0])
    trimmed = np.zeros((200, 240), bool)
    trimmed[: row + 5] = True
    wanted = {
        "level": "thorough",
        "approved": [1],
        "removed": [0, (row + 5) * 240],
        "added": [2 * 240 + 3, 4],  # painted back on afterwards
    }
    client("/repair", json.dumps(wanted).encode())
    result = np.asarray(Image.open(io.BytesIO(client("/download?strength=0"))))
    expected = mark & ~trimmed
    assert expected.any() and expected.sum() < mark.sum()
    expected[2, 3:7] = True
    assert np.array_equal((result != photo()).any(axis=2), expected)
    assert "Trimmed from the marks by hand" in client("/report").decode()


def test_only_the_spots_are_repaired_where_the_paint_is_still_there(client, monkeypatch):
    picture = np.full((200, 240, 3), (190, 140, 80), np.uint8)
    picture[::3, ::3] = (150, 100, 40)

    def pretend_spots(image):
        dark = image[..., 0] == 150
        return Spots(np.where(dark, -40, 0), dark & False, dark, image.shape[:2])

    monkeypatch.setattr(app, "find_spots", pretend_spots)
    mark = separate_marks(score_maps(), CUTOFFS).map == 1
    client("/photo", png(picture))
    marks = json.loads(client("/marks?level=thorough"))["marks"]
    assert [m["id"] for m in marks if m["ask"]] == [1]

    def repaired(**answer):
        wanted = {"level": "thorough", "approved": [1], **answer}
        client("/repair", json.dumps(wanted).encode())
        result = np.asarray(Image.open(io.BytesIO(client("/download?strength=0"))))
        return (result != picture).any(axis=2)

    assert np.array_equal(repaired(), mark)
    assert "the paint there is not gone" not in client("/report").decode()
    only_spots = repaired(painted=[1])
    spots = mark & (picture[..., 0] == 150)
    assert spots.any() and np.array_equal(only_spots, spots)
    assert "the paint there is not gone" in client("/report").decode()
    # Damage painted on by hand is repaired whatever the answer about the mark was.
    row, col = np.argwhere(mark & ~only_spots)[0]
    by_hand = repaired(painted=[1], added=[int(row * 240 + col), 1])
    assert by_hand[row, col] and by_hand.sum() == only_spots.sum() + 1


def test_a_close_up_is_part_of_the_photo(client):
    y, x = np.mgrid[:200, :240]
    slopes = np.stack([x, y, x // 2 + y // 2], axis=-1).astype(np.uint8)
    client("/photo", png(slopes))
    close = np.asarray(Image.open(io.BytesIO(client("/close?x=20&y=30&w=60&h=40"))))
    assert close.shape == (40, 60, 3)
    assert np.abs(close.astype(int) - slopes[30:70, 20:80]).max() < 12
    for box in ("x=200&y=0&w=60&h=40", "x=0&y=0&w=0&h=9", "x=-1&y=0&w=5&h=5", "x=a&y=0&w=5&h=5"):
        with pytest.raises(urllib.error.HTTPError, match="400"):
            client("/close?" + box)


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


def test_a_photo_that_cannot_be_checked_leaves_the_open_painting_alone(client, monkeypatch):
    client("/photo", png(photo()))

    def no_memory(photo, say):
        raise MemoryError("out of memory")

    monkeypatch.setattr(app, "analyse", no_memory)
    client("/photo", png(photo()[::-1]))
    assert "out of memory" in json.loads(client("/status"))["error"]
    client("/repair", b'{"level": "thorough", "approved": [1]}')
    result = np.asarray(Image.open(io.BytesIO(client("/download"))))
    mark = separate_marks(score_maps(), CUTOFFS).map == 1
    assert np.array_equal((result != photo()).any(axis=2), mark)


def test_an_older_tab_cannot_touch_the_painting_opened_after_it(client):
    client("/photo", png(photo()))
    older = client.painting
    client("/photo", png(photo()[::-1]))
    newer, client.painting = client.painting, older
    wanted = {"level": "thorough", "approved": [1], "clicked": [1], "learn": True}
    for path, body in [
        ("/repair", json.dumps(wanted).encode()),
        ("/suggest", b'{"level": "careful", "approved": [], "rejected": []}'),
        ("/marks", None),
        ("/download", None),
    ]:
        with pytest.raises(urllib.error.HTTPError, match="409"):
            client(path, body)
    client.painting = newer
    assert np.array_equal(np.asarray(Image.open(io.BytesIO(client("/download")))), photo()[::-1])
    assert not reviews.read_reviews()


def test_every_mark_is_in_one_group_and_far_marks_are_apart():
    scores = {kind: np.zeros((400, 400), np.float32) for kind in CUTOFFS}
    for left in (10, 40, 350):
        scores["missing_paint"][20:40, left : left + 15] = 0.9
    scores["thin_lines"][60:64, 10:60] = 0.9
    found = separate_marks(scores, CUTOFFS)
    groups = group_marks(found)
    assert sorted(i for g in groups for i in g.marks) == [m.id for m in found.marks]
    assert [(g.kind, g.place, len(g.marks)) for g in groups] == [
        ("missing_paint", "top left", 2),
        ("missing_paint", "top right", 1),
        ("thin_lines", "top left", 1),
    ]
    # Neighbours on different parts of the painting, such as a face and the wall, stay apart.
    areas = np.zeros((400, 400), np.int32)
    areas[:, 33:] = 1
    assert [len(g.marks) for g in group_marks(found, areas)] == [1, 1, 1, 1]
    assert group_marks(separate_marks({k: v * 0 for k, v in scores.items()}, CUTOFFS)) == []


def test_a_faded_patch_is_never_grouped():
    assert [len(g.marks) for g in group_marks(with_patch()) if g.kind == "faded_patches"] == [1]


def test_only_the_outline_that_was_approved_changes(client):
    client("/photo", png(photo()))
    assert json.loads(client("/outline", json.dumps({"clicks": []}).encode())) == {}
    clicks = {"clicks": [[120, 170, True]]}
    found = json.loads(client("/outline", json.dumps(clicks).encode()))
    assert found["best"] == 1 and len(found["choices"]) == 3
    # Outlining alone changes nothing.
    assert np.array_equal(np.asarray(Image.open(io.BytesIO(client("/download")))), photo())

    runs = found["choices"][0]["runs"]
    shown = np.zeros(200 * 240, bool)
    for start, length in zip(runs[::2], runs[1::2], strict=True):
        shown[start : start + length] = True
    assert found["choices"][0]["share"] == pytest.approx(shown.mean())
    wanted = {"level": "careful", "approved": [], "areas": [{"runs": runs, "repair": "fill"}]}
    client("/repair", json.dumps(wanted).encode())
    result = np.asarray(Image.open(io.BytesIO(client("/download"))))
    assert np.array_equal((result != photo()).any(axis=2), shown.reshape(200, 240))


@pytest.mark.parametrize(
    "path, body",
    [
        ("/outline", {"clicks": [[500, 10, True]]}),
        ("/outline", {"clicks": [[float("nan"), 10, True]]}),
        ("/repair", {"level": "careful", "approved": [], "areas": [{"runs": [0, 9]}]}),
        (
            "/repair",
            {"level": "careful", "approved": [], "areas": [{"runs": [0, 9], "repair": "x"}]},
        ),
        ("/repair", {"level": "careful", "approved": [], "added": [-5, 10]}),
        ("/repair", {"level": "careful", "approved": [], "added": [47_999, 10]}),
    ],
)
def test_outlines_that_make_no_sense_are_refused(client, path, body):
    client("/photo", png(photo()))
    with pytest.raises(urllib.error.HTTPError, match="400"):
        client(path, json.dumps(body).encode())


def test_runs_describe_a_mask_exactly():
    mask = np.zeros((4, 5), bool)
    mask[0, 3:] = mask[1, :2] = mask[3, 4] = True
    assert app.to_runs(mask) == [3, 4, 19, 1]
    assert app.to_runs(np.zeros((4, 5), bool)) == []


def test_answers_are_saved_only_when_asked_and_teach_the_next_painting(client):
    client("/photo", png(photo()))

    def suggest(yes, no):
        wanted = {"level": "thorough", "approved": yes, "rejected": no}
        return json.loads(client("/suggest", json.dumps(wanted).encode()))

    before = suggest([], [])
    # Marks 1 to 4 are missing paint, two cracks and a speck. Mark 5 is worn paint.
    assert set(before["chances"]) == {"1", "2", "3"} and before["reviewed"] == 0
    after = suggest([1, 4], [2])
    assert after["chances"]["2"] < before["chances"]["2"]
    assert "4" in after["chances"]  # there is something to go on for specks now

    wanted = {"level": "thorough", "approved": [1], "rejected": [2, 4], "added": [45700, 10]}
    wanted["clicked"] = [1, 2]
    client("/repair", json.dumps(wanted).encode())
    assert json.loads(client("/learned")) == {"paintings": 0, "saved": False, "test": False}
    client("/repair", json.dumps({**wanted, "learn": True}).encode())
    assert json.loads(client("/status"))["error"] == ""
    assert json.loads(client("/learned")) == {"paintings": 1, "saved": True, "test": False}
    (saved,) = reviews.read_reviews()
    assert saved.answers.tolist() == [1, 0, -1, 0]
    assert saved.clicked.tolist() == [True, True, False, False]
    first = separate_marks(score_maps(), CUTOFFS).map == 1
    assert saved.final[first].all() and saved.final.sum() == first.sum() + 10

    # The same photo doesn't learn from itself, but another one does.
    client("/photo", png(photo()))
    assert suggest([], [])["reviewed"] == 0
    assert not json.loads(client("/learned"))["saved"]
    client("/photo", png(photo()[:, ::-1]))
    # The speck was never clicked, only turned down with the rest, so specks are still unknown.
    assert suggest([], [])["reviewed"] == 1 and "4" not in suggest([], [])["chances"]
    client("/repair", json.dumps({**wanted, "learn": True, "clicked": [4]}).encode())
    client("/photo", png(photo()[::-1]))
    assert suggest([], [])["reviewed"] == 2 and "4" in suggest([], [])["chances"]
    client("/forget", b"{}")
    forgotten = suggest([], [])
    assert forgotten["reviewed"] == 0 and "4" not in forgotten["chances"]
    assert not reviews.read_reviews()


def test_a_mark_that_was_mostly_trimmed_away_teaches_nothing(client):
    client("/photo", png(photo()))
    first = separate_marks(score_maps(), CUTOFFS).map == 1
    most, bit = first.copy(), first.copy()
    most[:28] = False
    bit[22:] = False
    for trimmed, answer in ((most, reviews.NEITHER), (bit, 1)):
        runs = app.to_runs(trimmed)
        wanted = {"level": "thorough", "approved": [1], "removed": runs, "unsure": runs}
        client("/repair", json.dumps({**wanted, "clicked": [1], "learn": True}).encode())
        (saved,) = reviews.read_reviews()
        assert saved.answers.tolist() == [answer, -1, -1, -1]
        assert np.array_equal(saved.final, first & ~trimmed)
        assert np.array_equal(saved.unsure, trimmed)


def test_what_lies_under_a_mark_goes_with_the_nearest_piece_that_shows(client, monkeypatch):
    wear = np.zeros((200, 240), np.float32)
    wear[90:145, 60:200] = 0.6  # the crack in rows 98 to 105 runs across it
    monkeypatch.setitem(globals(), "WORN", wear)
    client("/photo", png(photo()))
    shown = separate_marks(score_maps(), CUTOFFS).map == 0
    refused = (wear > 0) & shown
    refused[:, :130] = False
    runs = app.to_runs(refused)
    wanted = {"level": "thorough", "approved": [5], "removed": runs, "refused": runs}
    client("/repair", json.dumps(wanted).encode())
    result = np.asarray(Image.open(io.BytesIO(client("/download?strength=0"))))
    changed = (result != photo()).any(axis=2)
    assert (changed & ~shown).any() and not changed[:, 130:].any()


def test_the_report_gives_the_real_reason_for_a_change_under_a_mark_without_a_yes(client):
    client("/photo", png(photo()))
    by_hand = [40 * 240 + 40, 10]
    client("/repair", json.dumps({"level": "thorough", "approved": [], "added": by_hand}).encode())
    page = client("/report").decode()
    assert "part of it was added by hand" in page and "another approved area" not in page


def test_a_repair_without_a_yes_or_no_is_not_something_learned(client):
    client("/photo", png(photo()))
    client("/repair", b'{"level": "thorough", "approved": [5], "learn": true}')
    client("/photo", png(photo()[::-1]))
    asked = b'{"level": "thorough", "approved": [], "rejected": []}'
    assert json.loads(client("/suggest", asked))["reviewed"] == 0


def test_a_notebook_that_cannot_be_made_says_so(client, monkeypatch):
    def offline(*args):
        raise urllib.error.URLError("no internet")

    client("/photo", png(photo()))
    monkeypatch.setattr(app, "ask_for_versions", offline)
    asked = {"hair": [0, 9], "hairline": [], "look": "brown", "count": 1}
    with pytest.raises(urllib.error.HTTPError, match="needs the internet"):
        client("/notebook", json.dumps(asked).encode())


@pytest.mark.parametrize(
    "values, kind",
    [
        (np.linspace(0, 65535, 240).astype(np.uint16), "PNG"),
        (np.linspace(0, 65535, 240).astype(np.int32), "TIFF"),
        (np.linspace(0, 1, 240).astype(np.float32), "TIFF"),
        (np.linspace(0, 255, 240).astype(np.float32), "TIFF"),
    ],
)
def test_grey_scans_with_fine_steps_keep_their_light_and_dark(values, kind):
    file = io.BytesIO()
    Image.fromarray(np.tile(values, (200, 1))).save(file, kind)
    opened = app.read_photo(file.getvalue())
    assert np.abs(opened[0, :, 0] - np.linspace(0, 255, 240)).max() <= 1


def test_photos_of_an_impossible_shape_or_size_say_what_is_wrong(monkeypatch):
    strip = np.zeros((290, 12000, 3), np.uint8)
    with pytest.raises(ValueError, match="too long and narrow"):
        app.read_photo(cv2.imencode(".png", strip)[1].tobytes())
    with pytest.raises(ValueError, match="too small"):
        app.read_photo(png(strip[:50, :200]))
    monkeypatch.setattr(app, "BIGGEST_PHOTO", 200 * 240 - 1)
    with pytest.raises(ValueError, match="too many pixels"):
        app.read_photo(png(photo()))

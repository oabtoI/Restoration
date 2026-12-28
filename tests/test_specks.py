import json
import threading
import urllib.error
import urllib.request
from collections import Counter
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from restoration.marking import spots
from restoration.marking.specks import SpeckHandler
from restoration.marking.spots import (
    DOTS,
    OTHERS,
    REPEATS,
    find_marks,
    read_answers,
    read_spots,
    save_answer,
)


@pytest.fixture
def spot(tmp_path, monkeypatch):
    monkeypatch.setattr(spots, "ANSWERS_PATH", tmp_path / "answers.json")
    return read_spots()[0][0]


@pytest.fixture
def address(spot):
    server = ThreadingHTTPServer(("127.0.0.1", 0), SpeckHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_spots_cover_every_painting_and_repeats_come_after_the_original():
    chosen, is_open = read_spots()
    ids = [s.id for s in chosen]
    assert len(set(ids)) == len(ids)
    assert 1 <= is_open <= len(chosen)
    originals = [s for s in chosen if not s.id.endswith("-again")]
    per_painting = Counter(s.object_id for s in originals)
    assert len(per_painting) == 30
    assert max(per_painting.values()) <= DOTS + OTHERS
    repeats = [i for i in ids if i.endswith("-again")]
    assert len(repeats) == REPEATS
    assert all(ids.index(i.removesuffix("-again")) < ids.index(i) for i in repeats)
    assert all((s.spot_x - s.x, s.spot_y - s.y) == (s.size // 2, s.size // 2) for s in chosen)


def test_filter_tells_round_marks_from_long_ones():
    image = np.full((200, 200, 3), 120, np.uint8)
    image[50:54, 60:64] = 230
    image[140:144, 30:34] = 20
    image[100:103, 80:110] = 230
    round_marks, others = find_marks(image)
    assert sorted((round(x), round(y)) for x, y in round_marks) == [(32, 142), (62, 52)]
    assert len(others) == 1
    assert others[0] == pytest.approx([94.5, 101], abs=1)


def test_page_saves_answers_and_a_new_one_replaces_the_old(spot, address):
    for answer in (b"unsure", b"speck"):
        urllib.request.urlopen(f"{address}/answer/{spot.id}", data=answer).close()
    assert read_answers() == {spot.id: "speck"}
    with urllib.request.urlopen(f"{address}/spots") as response:
        listed = json.load(response)["spots"]
    assert len(listed) == read_spots()[1]
    assert listed[0]["answer"] == "speck"


def test_unknown_answers_are_refused(spot):
    with pytest.raises(ValueError, match="must be one of"):
        save_answer(spot, "maybe")
    assert read_answers() == {}


@pytest.mark.parametrize(
    ("which", "data", "headers", "status"),
    [
        ("last", b"speck", {}, 404),  # not open yet
        ("first", b"maybe", {}, 400),
        ("first", b"speck" * 100, {}, 400),
        ("first", b"speck", {"Origin": "https://example.com"}, 403),
    ],
)
def test_bad_requests_are_refused(spot, address, which, data, headers, status):
    chosen, is_open = read_spots()
    if which == "last" and is_open == len(chosen):
        pytest.skip("every spot is open")
    target = chosen[-1] if which == "last" else spot
    request = urllib.request.Request(f"{address}/answer/{target.id}", data, headers)
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(request)
    assert error.value.code == status
    assert read_answers() == {}

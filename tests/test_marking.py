import http.client
import io
import itertools
import threading
import urllib.error
import urllib.request
from collections import Counter
from http.server import ThreadingHTTPServer

import numpy as np
import pytest
from PIL import Image

from restoration.labels import damage_mask, group_mask, scored_mask
from restoration.marking import crops, spots
from restoration.marking.crops import DIRT, NOT_SURE, SPECK, STAIN, load_marks, save_marks
from restoration.marking.server import Handler


@pytest.fixture
def crop(tmp_path, monkeypatch):
    monkeypatch.setattr(crops, "MARKS_DIR", tmp_path / "marks")
    monkeypatch.setattr(crops, "PAINTINGS_DIR", tmp_path / "met")
    return crops.read_crops()[0]


@pytest.fixture
def address(crop):
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def marks_with(crop, value):
    marks = np.zeros((crop.size, crop.size), np.uint8)
    marks[10:20, 30:50] = value
    return marks


def test_thirty_paintings_with_two_areas_each():
    per_painting = Counter(c.object_id for c in crops.read_crops())
    assert len(per_painting) == 30
    assert set(per_painting.values()) == {2}


def test_marks_are_scored_as_surface_marks_and_unsure_areas_are_skipped():
    labels = np.array([0, SPECK, DIRT, STAIN, NOT_SURE])
    assert group_mask(labels, "surface_marks").tolist() == [False, True, True, True, False]
    assert damage_mask(labels).tolist() == [False, True, True, True, False]
    assert scored_mask(labels).tolist() == [True, True, True, True, False]


def test_saved_marks_come_back_unchanged(crop):
    assert load_marks(crop) is None
    save_marks(crop, marks_with(crop, STAIN))
    assert np.array_equal(load_marks(crop), marks_with(crop, STAIN))


def test_unknown_marks_are_refused(crop):
    with pytest.raises(ValueError, match="unknown"):
        save_marks(crop, marks_with(crop, 77))
    assert load_marks(crop) is None


def test_page_saves_and_reloads_marks(crop, address):
    marks = marks_with(crop, SPECK)
    urllib.request.urlopen(f"{address}/marks/{crop.id}", data=marks.tobytes()).close()
    with urllib.request.urlopen(f"{address}/marks/{crop.id}") as response:
        assert response.read() == marks.tobytes()
    assert np.array_equal(load_marks(crop), marks)


def test_image_is_the_right_area_at_full_size(crop, address):
    crops.PAINTINGS_DIR.mkdir()
    painting = np.zeros((crop.y + crop.size + 5, crop.x + crop.size + 5, 3), np.uint8)
    painting[crop.y : crop.y + crop.size, crop.x : crop.x + crop.size] = 200
    Image.fromarray(painting).save(crops.PAINTINGS_DIR / f"{crop.object_id}.jpg", quality=100)
    with urllib.request.urlopen(f"{address}/image/{crop.id}") as response:
        area = np.asarray(Image.open(response))
    assert area.shape == (crop.size, crop.size, 3)
    assert area[8:-8, 8:-8].min() > 190


def test_whole_painting_has_a_box_around_the_area(crop, address):
    crops.PAINTINGS_DIR.mkdir()
    size = (crop.x + crop.size + 800, crop.y + crop.size + 800)
    Image.new("RGB", size, "red").save(crops.PAINTINGS_DIR / f"{crop.object_id}.jpg")
    with urllib.request.urlopen(f"{address}/whole/{crop.id}") as response:
        whole = Image.open(response).convert("RGB")
    assert max(whole.size) == crops.WHOLE_SIZE
    scale = crops.WHOLE_SIZE / max(size)
    middle = round((crop.y + crop.size / 2) * scale)
    assert min(whole.getpixel((round(crop.x * scale) + 4, middle))) > 200  # the white line
    red, green, _ = whole.getpixel((round((crop.x + crop.size / 2) * scale), middle))
    assert red > 200 and green < 60  # the painting itself is still visible inside


@pytest.mark.parametrize(
    ("path", "data", "headers", "status"),
    [
        ("/marks/unknown", None, {}, 404),
        ("/marks/../../README.md", None, {}, 404),
        ("/marks/{id}", b"too short", {}, 400),
        ("/crops", None, {"Host": "example.com"}, 403),
        ("/crops", None, {"Origin": "https://example.com"}, 403),
    ],
)
def test_bad_requests_are_refused(crop, address, path, data, headers, status):
    request = urllib.request.Request(address + path.format(id=crop.id), data, headers)
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(request)
    assert error.value.code == status
    assert load_marks(crop) is None


def test_a_download_that_breaks_off_is_reported_and_not_kept(crop, address, monkeypatch):
    class Broken(io.BytesIO):
        def read(self, *_):
            raise http.client.IncompleteRead(b"half")

    real = urllib.request.urlopen
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda url, **more: Broken() if "http://127" not in str(url) else real(url, **more),
    )
    with pytest.raises(urllib.error.HTTPError) as error:
        real(f"{address}/image/{crop.id}")
    assert error.value.code == 502
    assert not list(crops.PAINTINGS_DIR.glob("*"))


def test_marks_to_judge_are_never_too_close_together(crop, monkeypatch):
    close = np.array([[300 + 9 * n, 300] for n in range(9)], float)
    monkeypatch.setattr(spots, "load_crop", lambda area: np.zeros((1, 1, 3)))
    monkeypatch.setattr(spots, "find_marks", lambda image: (close, np.zeros((0, 2))))
    places = {(s.object_id, s.spot_x, s.spot_y) for s in spots.build_spots()}
    assert len(places) > 30
    for a, b in itertools.combinations(places, 2):
        assert a[0] != b[0] or np.hypot(a[1] - b[1], a[2] - b[2]) >= spots.APART

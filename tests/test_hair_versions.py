import base64
import io
import json
import re
import urllib.error

import numpy as np
import pytest
from PIL import Image
from test_app import client, photo, png  # noqa: F401 - client is a fixture

from restoration.repair.record import GUESSED
from restoration.style.versions import pack, paint_job, read_job, unpack

HAIR, LINE = np.zeros((2, 200, 240), bool)
HAIR[20:90, 60:150] = True
LINE[80:100, 70:140] = True


def runs(mask):
    flat = np.flatnonzero(mask)
    return [n for i in flat for n in (int(i), 1)]


def wanted(**changes):
    asked = {"hair": runs(HAIR), "hairline": runs(LINE), "look": "dark <b>brown</b>", "count": 2}
    return json.dumps(asked | changes).encode()


def job_in(notebook):
    """The files of the job inside a notebook."""
    sources = [cell["source"] for cell in json.loads(notebook)["cells"]]
    stored = next(re.search(r"^FILES = (.*)$", s, re.M) for s in sources if "FILES = " in s)
    return {name: base64.b64decode(data) for name, data in json.loads(stored[1]).items()}


def pretend_painter(image, mask, sentence, reference, seed):
    result = image.copy()
    result[mask] = 30 + 60 * seed
    return result


def painted(files):
    return pack(paint_job(read_job(files), pretend_painter, lambda text: None))


def picture(client):  # noqa: F811
    return np.asarray(Image.open(io.BytesIO(client("/download"))))


def test_a_version_changes_the_picture_only_once_it_is_picked(client):  # noqa: F811
    client("/photo", png(photo()))
    job = job_in(client("/notebook", wanted()))
    client("/versions", painted(job))
    assert json.loads(client("/status"))["error"] == ""
    assert json.loads(client("/versions")) == {"count": 2, "picked": 0, "look": "dark <b>brown</b>"}
    assert np.array_equal(picture(client), photo())

    client("/pick", b'{"version": 2}')
    second, area = picture(client), HAIR | LINE
    assert np.array_equal(second[~area], photo()[~area]) and (second != photo())[area].mean() > 0.9
    certainty = np.asarray(Image.open(io.BytesIO(client("/changes"))))[..., 0]
    assert np.array_equal(certainty == GUESSED, area)
    page = client("/report").decode()
    assert "picked version 2" in page and "shown 2 versions" in page and "Lost part rebuilt" in page
    assert "dark &lt;b&gt;brown" in page and "strip of skin" in page

    client("/pick", b'{"version": 1}')
    assert picture(client)[HAIR].mean() < second[HAIR].mean() - 20
    client("/pick", b'{"version": 0}')
    assert np.array_equal(picture(client), photo())


def test_a_picked_version_stays_on_top_of_other_repairs(client):  # noqa: F811
    client("/photo", png(photo()))
    client("/versions", painted(job_in(client("/notebook", wanted()))))
    client("/pick", b'{"version": 1}')
    hair = picture(client)
    far = [190 * 240 + 100, 10]
    client("/repair", json.dumps({"level": "careful", "approved": [], "added": far}).encode())
    both = picture(client)
    assert np.array_equal(both[HAIR | LINE], hair[HAIR | LINE])
    assert (both[190, 100:110] == 7).all()
    client("/photo", png(photo()))
    with pytest.raises(urllib.error.HTTPError, match="404"):
        client("/versions")


def test_versions_of_another_photo_are_refused(client):  # noqa: F811
    client("/photo", png(photo()))
    versions = painted(job_in(client("/notebook", wanted())))
    client("/photo", png(255 - photo()))
    client("/versions", versions)
    assert "another photo" in json.loads(client("/status"))["error"]


def test_broken_files_of_versions_are_refused(client):  # noqa: F811
    client("/photo", png(photo()))
    job = job_in(client("/notebook", wanted()))
    whole = unpack(painted(job))
    words = json.loads(job["job.json"])
    for data, problem in [
        (b"not a zip", "isn't a file"),
        (pack({"a.txt": b""}), "isn't a file"),
        (pack(job), "missing"),
        (pack(whole | {"job.json": json.dumps(words | {"corner": [200, 0]}).encode()}), "fit"),
        (pack(whole | {"hair.png": b"broken"}), "isn't a file"),
    ]:
        client("/versions", data)
        assert problem in json.loads(client("/status"))["error"]


@pytest.mark.parametrize(
    "changes", [{"hair": []}, {"look": "  "}, {"look": "x" * 201}, {"count": 7}, {"hair": [-1, 5]}]
)
def test_a_notebook_needs_hair_a_description_and_a_fair_number(client, changes):  # noqa: F811
    client("/photo", png(photo()))
    with pytest.raises(urllib.error.HTTPError, match="400"):
        client("/notebook", wanted(**changes))


def test_a_part_is_rebuilt_only_inside_its_outline(client):  # noqa: F811
    client("/photo", png(photo()))
    book = client("/notebook", wanted(kind="part", look="", hairline=[]))
    job = job_in(book)
    assert read_job(job).kind == "part"
    client("/versions", painted(job))
    client("/pick", b'{"version": 1}')
    assert np.array_equal(picture(client)[~HAIR], photo()[~HAIR])
    page = client("/report").decode()
    assert "Rebuilt part" in page and "the paint around it" in page and "hair" not in page.lower()


def test_a_version_that_does_not_exist_cannot_be_picked(client):  # noqa: F811
    client("/photo", png(photo()))
    client("/versions", painted(job_in(client("/notebook", wanted()))))
    for n in (3, -1, True, "1"):
        with pytest.raises(urllib.error.HTTPError, match="400"):
            client("/pick", json.dumps({"version": n}).encode())


def test_the_code_in_the_notebook_is_valid(client):  # noqa: F811
    client("/photo", png(photo()))
    book = json.loads(client("/notebook", wanted(hairline=[])))
    for cell in book["cells"]:
        if cell["cell_type"] == "code":
            lines = [x for x in cell["source"].splitlines() if x[:1] not in ("!", "%")]
            compile("\n".join(lines), "cell", "exec")

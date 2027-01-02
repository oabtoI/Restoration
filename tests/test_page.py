"""Uses the app's page in a real browser. Needs Google Chrome."""

import io
import json
import os

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("torch", reason="needs the extra packages: pip install -e '.[model]'")
playwright = pytest.importorskip("playwright.sync_api", reason="needs pip install -e '.[dev]'")

from test_app import client, photo, png  # noqa: E402, F401

CRACK = 3  # the long crack, which is wide enough to go through piece by piece


@pytest.fixture(scope="module")
def browser():
    with playwright.sync_playwright() as p:
        try:
            chrome = p.chromium.launch(channel="chrome")
        except playwright.Error:
            if os.environ.get("CI"):
                raise  # never skip there without anyone noticing
            pytest.skip("needs Google Chrome")
        yield chrome
        chrome.close()


@pytest.fixture
def open_tab(browser, client):  # noqa: F811
    tabs = []

    def open_tab(picture=None):
        tab = browser.new_page(viewport={"width": 1200, "height": 800})
        tabs.append(tab)
        tab.goto(client.address)
        upload = {"name": "a.png", "mimeType": "image/png"}
        tab.set_input_files(
            "#file", {**upload, "buffer": png(photo() if picture is None else picture)}
        )
        ready(tab)
        tab.click("#thorough")
        ready(tab)
        return tab

    yield open_tab
    for tab in tabs:
        tab.close()


def ready(tab):
    tab.wait_for_function("before && !busy")


def saved_picture(tab):
    """The repaired picture of whatever painting this tab shows."""
    data = tab.evaluate(
        "async () => [...new Uint8Array(await (await get('/download?strength=0')).arrayBuffer())]"
    )
    return np.asarray(Image.open(io.BytesIO(bytes(data))))


def split_crack(tab):
    """Start checking, and go through the long crack piece by piece."""
    tab.evaluate(f"startCheck(groups.filter(g => g.marks.includes({CRACK})))")
    tab.evaluate(f"check.list = [{{ ...groupOf[{CRACK}], marks: [{CRACK}] }}]; goTo(0)")
    tab.click("#split")
    return tab.evaluate("check.list.map(p => p.said ?? null)")


def test_splitting_a_mark_again_keeps_the_answer_for_each_piece(open_tab):
    tab = open_tab()
    assert set(split_crack(tab)) == {None}
    tab.click("#yes")
    tab.click("#no")
    tab.click("#stopCheck")
    said = split_crack(tab)
    assert said[:2] == [True, False] and set(said[2:]) == {None}
    refused = tab.evaluate("check.list.slice(1).map(p => p.part.slice(0, 4))")
    tab.click("#stopCheck")
    tab.click("#repair")
    ready(tab)
    changed = (saved_picture(tab) != photo()).any(axis=2)
    assert changed.any()
    for left, top, right, bottom in refused:
        assert not changed[top : bottom + 1, left : right + 1].any()


def test_a_repair_in_an_older_tab_never_reaches_another_painting(open_tab):
    older = open_tab()
    older.evaluate("toggleMarks([2])")
    newer = open_tab(photo()[::-1])
    older.click("#repair")
    ready(older)
    assert "Another photo was opened" in older.inner_text("#message")
    assert np.array_equal(saved_picture(newer), photo()[::-1])
    assert json.loads(newer.evaluate("fetch('/status').then(r => r.text())"))["error"] == ""

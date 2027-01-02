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


def press(tab, kind):
    tab.click(f"[data-kind={kind}] > button")
    tab.wait_for_timeout(200)  # for the new suggestions


def test_a_rejected_mark_is_a_no_and_is_never_suggested_again(open_tab):
    tab = open_tab()
    press(tab, "missing_paint")
    assert tab.evaluate("approved.has(1)")
    press(tab, "missing_paint")
    assert tab.evaluate("rejected.has(1) && ownAnswers.has(1) && !approved.has(1)")
    assert not tab.evaluate("likely().some(m => m.id === 1)")


def drag(tab, points, button="left"):
    """Drag over the painting, in pixels of the painting."""
    box = tab.evaluate(
        "(({x, y, width}) => [x, y, width / W])($('overlay').getBoundingClientRect())"
    )
    at = [(box[0] + x * box[2], box[1] + y * box[2]) for x, y in points]
    tab.mouse.move(*at[0])
    tab.mouse.down(button=button)
    for point in at[1:]:
        tab.mouse.move(*point, steps=4)
    return lambda: tab.mouse.up(button=button)


def add_area(tab):
    tab.evaluate("addArea({ runs: [0, 50], share: 0.01 }, 'repaint all')")


def test_undo_takes_back_outlined_areas_one_step_at_a_time(open_tab):
    tab = open_tab()
    count = "areas.length"
    add_area(tab)
    add_area(tab)
    tab.click("#undo")
    assert tab.evaluate(count) == 1
    tab.click("#areas button")
    assert tab.evaluate(count) == 0
    tab.click("#undo")
    assert tab.evaluate(count) == 1
    tab.click("#undo")
    assert tab.evaluate(count) == 0 and tab.is_disabled("#undo")


def test_only_a_real_drag_with_the_main_button_does_something(open_tab):
    tab = open_tab()
    drag(tab, [(50, 40)], "right")()
    drag(tab, [(50, 40)], "middle")()
    assert tab.evaluate("approved.size") == 0
    drag(tab, [(50, 40)])()
    assert tab.evaluate("approved.size") > 0
    tab.click("#lasso")
    drag(tab, [(50, 40)])()
    assert tab.evaluate("history.length") == 0


def test_a_shortcut_cannot_change_the_tool_in_the_middle_of_a_drag(open_tab):
    tab = open_tab()
    split_crack(tab)
    tab.click("#lassoCut")
    left, top, right, bottom = tab.evaluate("around(check.list[0])")
    x, y = (left + right) / 2, (top + bottom) / 2
    let_go = drag(tab, [(x - 8, y - 8), (x + 8, y - 8), (x + 8, y + 8), (x - 8, y + 8)])
    tab.keyboard.press("s")
    let_go()
    assert tab.evaluate("removed.includes(1) && !added.includes(1)")


def test_a_late_close_up_never_covers_the_finished_check(open_tab):
    tab = open_tab()
    tab.route("**/close?*", lambda route: (tab.wait_for_timeout(300), route.continue_()))
    split_crack(tab)
    for _ in range(tab.evaluate("check.list.length")):
        tab.evaluate("answer(false)")
    tab.wait_for_timeout(1500)
    assert tab.is_visible("#checkEnd") and not tab.is_visible("#close")

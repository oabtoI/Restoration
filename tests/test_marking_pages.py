"""The two marking pages, in a real browser."""

import pytest
from test_marking import address, crop  # noqa: F401 - fixtures
from test_page import browser  # noqa: F401 - a fixture
from test_specks import address as speck_address  # noqa: F401
from test_specks import spot  # noqa: F401


@pytest.fixture
def tab(browser, address):  # noqa: F811
    tab = browser.new_page(viewport={"width": 1200, "height": 800})
    yield tab
    tab.close()


def test_a_key_in_the_middle_of_a_stroke_does_not_open_another_area(tab, address):  # noqa: F811
    tab.goto(address)
    stayed = tab.evaluate(
        """async () => {
          marks = new Uint8Array(1); action = "paint"; busy = false;
          const before = index;
          await go(1, false);
          return index === before && !busy;
        }"""
    )
    assert stayed


def test_the_page_never_says_finished_when_the_last_mark_did_not_open(tab, speck_address):  # noqa: F811
    last = {"id": "1-1", "answer": "speck", "title": "", "artist": "", "size": 320}
    tab.route("**/spots", lambda route: route.fulfill(json={"spots": [last], "total": 1}))
    tab.route("**/image/1-1", lambda route: route.fulfill(status=502))
    tab.goto(speck_address)
    tab.wait_for_function("/Could not open|All done/.test(document.body.innerText)")
    assert "Could not open" in tab.inner_text("body")

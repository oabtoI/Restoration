import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch", reason="needs the extra packages: pip install -e '.[model]'")

from restoration.app.analyse import add_faded, separate_marks  # noqa: E402
from restoration.real_damage.run import choose, read_list, summarise, zone_mask  # noqa: E402

CORNER = [{"why": "wall", "corners": [[0, 0], [0.5, 0], [0.5, 0.5], [0, 0.5]]}]


def marks():
    scores = {k: np.zeros((200, 200), np.float32) for k in ("missing_paint", "thin_lines")}
    scores["specks"] = np.zeros((200, 200), np.float32)
    scores["missing_paint"][20:60, 20:60] = 0.9  # inside the corner
    scores["missing_paint"][120:160, 120:160] = 0.9
    scores["thin_lines"][90:94, 80:180] = 0.9  # starts in the corner but is mostly outside it
    return separate_marks(scores, dict.fromkeys(scores, 0.5))


def test_marks_mostly_in_a_leave_zone_are_rejected():
    found = marks()
    leave = zone_mask(CORNER, (200, 200))
    assert choose(found, leave) == {2, 3}
    assert choose(found, np.zeros((200, 200), bool)) == {1, 2, 3}


def test_faded_patches_are_chosen_by_their_whole_area():
    strength = np.zeros((200, 200), np.float32)
    strength[110:190, 110:190] = 0.8  # lies under the second mark as well
    found = add_faded(marks(), strength, 0.5)
    assert 4 in choose(found, zone_mask(CORNER, (200, 200)))


def test_zones_fit_any_size():
    small, large = zone_mask(CORNER, (100, 60)), zone_mask(CORNER, (1000, 600))
    assert small.mean() == pytest.approx(large.mean(), abs=0.02)


def test_every_painting_has_a_source_and_was_never_trained_on():
    paintings = read_list()
    assert len(paintings) == 20 and len({p["id"] for p in paintings}) == 20
    for painting in paintings:
        assert painting["licence"] == "CC0 1.0" and painting["page"].startswith("https://")
        assert all(0 <= n <= 1 for z in painting["leave"] for c in z["corners"] for n in c)
    used = set()

    def collect(value):
        if isinstance(value, dict):
            for item in value.values():
                collect(item)
        elif isinstance(value, list):
            for item in value:
                collect(item)
        elif isinstance(value, int):
            used.add(value)

    for path in Path("splits").glob("*.json"):
        if path.name != "real_damage.json":
            collect(json.loads(path.read_text(encoding="utf-8")))
    met = {int(p["page"].rsplit("/", 1)[1]) for p in paintings if "metmuseum" in p["page"]}
    assert met and not met & used


def test_a_summary_never_mixes_versions_of_the_app(tmp_path, capsys):
    for name, app in [("a", "new"), ("b", "old"), ("c", "new"), ("d", None)]:
        (tmp_path / name).mkdir()
        (tmp_path / name / "result.json").write_text(json.dumps({"id": name, "app": app}))
    found = summarise(tmp_path, "new")
    assert [r["id"] for r in found["paintings"]] == ["a", "c"]
    assert "Left out 2" in capsys.readouterr().out

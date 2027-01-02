import json

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("torch", reason="needs the extra packages: pip install -e '.[model]'")

from restoration.era import guided  # noqa: E402
from restoration.era.dates import read_years, years_apart  # noqa: E402
from restoration.era.looks import rename  # noqa: E402
from restoration.era.search import find, real_damage_ids, score  # noqa: E402
from restoration.style import notebook as app_notebook  # noqa: E402
from restoration.varnish.paintings import read_groups  # noqa: E402


@pytest.mark.parametrize(
    "text, years",
    [
        ("1856", (1856, 1856)),
        ("ca. 1657", (1647, 1667)),
        ("1475–99", (1475, 1499)),
        ("1830-50", (1830, 1850)),
        ("1905–8", (1905, 1908)),
        ("ca. 1707–8", (1697, 1718)),
        ("15th century style", None),
        ("bequest of 1856, ca. 1850", (1840, 1866)),
        ("1520s", (1520, 1529)),
        ("17th century", (1600, 1699)),
        ("mid-15th century", (1433, 1466)),
        ("first half 14th century", (1300, 1349)),
        ("late 15th–early 16th century", (1466, 1533)),
        ("nan", None),
        ("A.D. 190–210", None),
        (None, None),
    ],
)
def test_dates_are_read_as_spans(text, years):
    assert read_years(text) == years


def test_years_apart_is_zero_when_spans_touch():
    assert years_apart((1600, 1650), (1640, 1700)) == 0
    assert years_apart((1600, 1650), (1700, 1710)) == years_apart((1700, 1710), (1600, 1650)) == 50


def test_find_sorts_by_looks_and_keeps_to_the_time():
    library = np.eye(4, dtype=np.float32)
    wanted = np.array([0.1, 0.9, 0.5, 0.3], np.float32)
    years = [(1500, 1500), (1800, 1800), (1510, 1510), (1505, 1505)]
    assert find(wanted, library).tolist() == [1, 2, 3, 0]
    assert find(wanted, library, years, (1500, 1500)).tolist() == [2, 3, 0]


def test_a_search_that_sees_time_scores_above_random():
    years = [(1500, 1500)] * 20 + [(1800, 1800)] * 20
    library = np.repeat(np.eye(2, dtype=np.float32), 20, axis=0)
    found = score(library[[0, 39]], library, [years[0], years[39]], years)
    assert found["right_time"] == 1 and found["right_time_at_random"] == 0.5
    assert found["years_off"] == 0


def test_clip_names_are_translated():
    table = np.arange(6)

    class Table:
        def chunk(self, count):
            return np.split(table, count)

    names = rename(
        {
            "backbone.transformer.resblocks.3.attn.in_proj_weight": Table(),
            "backbone.transformer.resblocks.3.mlp.c_fc.bias": 1,
            "backbone.proj": 2,
            "last_layer_style": 3,
        }
    )
    start = "encoder.layers.3."
    assert set(names) == {start + "mlp.fc1.bias"} | {
        f"{start}self_attn.{job}_proj.weight" for job in "qkv"
    }
    assert names[start + "self_attn.k_proj.weight"].tolist() == [2, 3]


def test_the_plan_keeps_test_paintings_out_of_the_library():
    plan = json.loads(guided.PLAN_PATH.read_text(encoding="utf-8"))["paintings"]
    library = {row["object_id"] for row in read_groups()["train"]}
    assert [entry["object_id"] for entry in plan] == list(guided.PAINTINGS)
    for entry in plan:
        assert entry["object_id"] not in library | real_damage_ids()
        assert set(entry["references"].values()) <= library - real_damage_ids()
        for way in ("same_time", "both"):
            assert years_apart(entry["years"], entry["reference_years"][way]) <= guided.CLOSE


def test_holes_are_uneven_and_leave_room_around_them():
    lost = guided.hole(1)
    rows, columns = np.nonzero(lost)
    assert 0.03 < lost.mean() < 0.2
    assert rows.min() > 100 and columns.max() < guided.SIDE - 100
    assert (guided.hole(2) != lost).any()


def test_a_perfect_painter_wins_and_the_rest_of_the_picture_stays(tmp_path, monkeypatch):
    """The whole test, with a small picture and a painter that only copies when it is shown help."""
    rng = np.random.default_rng(0)
    photo = np.kron(rng.integers(0, 255, (40, 40, 3)), np.ones((20, 20, 1))).astype(np.uint8)
    monkeypatch.setattr(guided, "load_painting", lambda number: Image.fromarray(photo))
    monkeypatch.setattr(guided, "fill", lambda p, m: np.where(m[..., None], 128, p).astype("uint8"))
    references = {"same_time": 4, "alike": 5, "both": 5}
    entry = {"object_id": 1, "years": [1600, 1600], "square": [0, 0, 1], "references": references}
    plan = {"paintings": [entry]}
    real = guided.cut(guided.without_edge(photo), entry["square"])
    seen = []

    def painter(picture, mask, sentence, shown, seed):
        seen.append((sentence, shown is not None, seed))
        return picture if shown is None else real

    guided.paint_all(tmp_path, painter, plan)
    assert len(seen) == 12 and sum(shown for _, shown, _ in seen) == 6
    assert sum("around 1600" in sentence for sentence, _, _ in seen) == 3
    kept = np.asarray(Image.open(tmp_path / "1-both-0.png"))
    np.testing.assert_array_equal(kept[~guided.hole(1)], real[~guided.hole(1)])
    guided.paint_all(tmp_path, painter, plan)
    assert len(seen) == 12  # finished pictures aren't painted again

    def describe(picture):
        small = picture[::16, ::16].astype(np.float32) + 1
        return small / np.linalg.norm(small, axis=-1, keepdims=True)

    found = guided.score_all(tmp_path, plan, describe)["ways"]
    assert found["both"]["colour_error"]["mean"] < found["plain"]["colour_error"]["mean"]
    assert found["both"]["colour_error"]["paintings_better"] == 1


def test_notebooks_get_the_app_from_the_main_branch():
    assert "--branch" not in app_notebook.INSTALL


def test_the_era_notebook_fits_on_kaggle():
    from restoration.era.notebook import notebook

    data = notebook()
    assert len(data) < app_notebook.BIGGEST
    for cell in json.loads(data)["cells"]:
        if cell["cell_type"] == "code":
            lines = [x for x in cell["source"].splitlines() if x[:1] not in "!%"]
            compile("\n".join(lines), "cell", "exec")

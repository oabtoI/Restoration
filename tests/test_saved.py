import numpy as np
import pytest

from restoration.jpeg import as_jpeg
from restoration.saved import check_made_from, whole_file


def test_a_file_that_was_not_finished_leaves_the_old_one_alone(tmp_path):
    path = tmp_path / "new folder" / "notes.txt"
    with whole_file(path) as file:
        file.write(b"first")
    with pytest.raises(KeyboardInterrupt), whole_file(path) as file:
        file.write(b"sec")
        raise KeyboardInterrupt
    assert path.read_bytes() == b"first"
    assert [p.name for p in path.parent.iterdir()] == ["notes.txt"]


def test_saved_work_is_refused_once_its_source_has_changed(tmp_path):
    source, saved = tmp_path / "model.pt", tmp_path / "maps"
    source.write_bytes(b"old weights")
    check_made_from(saved, source, 3)
    check_made_from(saved, source, 4)  # nothing was saved yet, so nothing can be out of date
    with whole_file(saved / "one.npz") as file:
        file.write(b"map")
    check_made_from(saved, source, 4)
    with pytest.raises(ValueError, match="made by other"):
        check_made_from(saved, source, 3)
    source.write_bytes(b"new weights")
    with pytest.raises(ValueError, match="made by other"):
        check_made_from(saved, source, 4)


def test_older_work_without_a_note_is_used_with_a_warning_every_time(tmp_path, capsys):
    (tmp_path / "maps").mkdir()
    (tmp_path / "maps" / "one.npz").write_bytes(b"map")
    for _ in range(2):
        check_made_from(tmp_path / "maps", "anything")
        assert "can't tell" in capsys.readouterr().out


def test_jpeg_smears_colour_and_not_brightness():
    """A JPEG keeps green best of all, and blue worst. Swapped channels would do it to red."""
    picture = np.random.default_rng(0).integers(0, 255, (64, 64, 3)).astype(np.uint8)
    lost = np.abs(as_jpeg(picture, 80).astype(int) - picture).mean(axis=(0, 1))
    assert lost[1] < lost[0] < lost[2]

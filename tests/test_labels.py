import io

import numpy as np
import pytest
from PIL import Image

from restoration.data.artefact import decode_labels
from restoration.labels import CLASSES, GROUPS, UNGROUPED, damage_mask, group_scored_mask


def image_file(array):
    """Save as TIFF, because it can hold the 32-bit integers that ARTeFACT uses."""
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="TIFF")
    return buffer.getvalue()


def test_every_class_belongs_to_exactly_one_place():
    placed = [c for classes in GROUPS.values() for c in classes] + list(UNGROUPED)
    assert sorted(placed) == sorted(CLASSES)


def test_background_is_neither_damage_nor_scored():
    labels = np.array([0, 2, 9, 255], dtype=np.uint8)
    assert damage_mask(labels).tolist() == [False, True, True, False]
    assert group_scored_mask(np.array([0, 8, 2, 255])).tolist() == [True, False, True, False]


def test_32_bit_label_files_keep_their_class_numbers():
    labels = np.array([[0, 2], [9, 255]], dtype=np.int32)
    assert Image.open(io.BytesIO(image_file(labels))).mode.startswith("I")
    assert decode_labels(image_file(labels)).tolist() == [[0, 2], [9, 255]]


def test_unknown_class_numbers_are_an_error():
    with pytest.raises(ValueError, match="unknown"):
        decode_labels(image_file(np.array([[0, 77]], dtype=np.uint8)))

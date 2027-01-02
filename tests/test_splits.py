import json

import cv2
import numpy as np

from restoration.data.artefact import read_index
from restoration.data.duplicates import MIN_MATCHES, describe, matching_points, read_duplicates
from restoration.splits import (
    SPLIT_PATH,
    build_split,
    group_linked,
    read_series,
    read_split,
    series_of,
)


def test_linked_images_stay_together():
    groups = group_linked("abcde", [("a", "b"), ("b", "c"), ("d", "outside")])
    assert groups == [["a", "b", "c"], ["d"], ["e"]]


def test_saved_split_matches_the_code():
    assert json.loads(SPLIT_PATH.read_text()) == build_split()


def test_every_painting_is_tested_exactly_once():
    paintings = sorted(r.id for r in read_index() if r.is_painting)
    tested = [i for fold in range(5) for i in read_split(fold)[2]]
    assert len(paintings) == 49
    assert sorted(tested) == paintings


def test_no_artwork_or_series_is_in_both_training_and_test():
    pairs = read_duplicates() + read_series()
    for fold in range(5):
        train, extra, test = read_split(fold)
        training = set(train) | set(extra)
        assert not training & set(test)
        for a, b in pairs:
            assert not (a in test and b in training)
            assert not (b in test and a in training)


def test_every_fold_has_both_materials():
    material = {r.id: r.material for r in read_index()}
    for fold in range(5):
        assert {material[i] for i in read_split(fold)[2]} == {"Canvas", "Wood"}


def test_series_file_only_names_paintings():
    paintings = {r.id for r in read_index() if r.is_painting}
    assert {i for pair in read_series() for i in pair} <= paintings


def picture(seed):
    noise = np.random.default_rng(seed).integers(0, 255, (40, 40), dtype=np.uint8)
    return cv2.resize(noise, (600, 600), interpolation=cv2.INTER_CUBIC)


def test_a_crop_is_recognised_as_the_same_artwork():
    whole = picture(0)
    crop = cv2.resize(whole[150:450, 100:400], (450, 450))
    assert matching_points(describe(whole), describe(crop)) >= MIN_MATCHES
    assert matching_points(describe(whole), describe(picture(1))) < MIN_MATCHES


def test_panels_of_a_series_get_the_same_number_in_any_order():
    (a, b), *_ = read_series()
    other = next(
        i for fold in range(5) for i in read_split(fold)[2] if len(set(series_of([a, i]))) == 2
    )
    numbers = series_of([a, other, b])
    assert numbers[0] == numbers[2] != numbers[1]

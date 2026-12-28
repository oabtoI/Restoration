"""Find photos that show the same artwork, so it can't end up in both training and test.

    python -m restoration.data.duplicates

Compares every painting with every other image by matching small distinctive details (SIFT). This
also catches crops and different photos of one artwork, which comparing whole images would miss.
"""

import csv
from pathlib import Path

import cv2
import numpy as np

from restoration.data.artefact import THUMBNAIL_DIR, read_index

DUPLICATES_PATH = Path("data/artefact_duplicates.csv")
MIN_MATCHES = 25


def describe(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Positions and descriptions of the most distinctive points in a grey image."""
    points, descriptors = cv2.SIFT_create(nfeatures=1500).detectAndCompute(gray, None)
    return np.float32([p.pt for p in points]).reshape(-1, 2), descriptors


def matching_points(a: tuple, b: tuple) -> int:
    """How many points line up between two images after one consistent shift, turn and zoom."""
    (points_a, desc_a), (points_b, desc_b) = a, b
    if desc_a is None or desc_b is None or len(desc_a) < 4 or len(desc_b) < 4:
        return 0
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc_a, desc_b, k=2)
    good = [best for best, second in pairs if best.distance < 0.7 * second.distance]
    # Repeated texture sends many points to one spot, which would count as a false match.
    good = list({m.trainIdx: m for m in good}.values())
    if len(good) < 8:
        return 0
    source = points_a[[m.queryIdx for m in good]]
    target = points_b[[m.trainIdx for m in good]]
    _, inliers = cv2.estimateAffinePartial2D(source, target, ransacReprojThreshold=5)
    return 0 if inliers is None else int(inliers.sum())


def find_duplicates(thumbnail_dir: Path = THUMBNAIL_DIR) -> list[tuple[str, str, int]]:
    records = read_index()
    features = {}
    for record in records:
        gray = cv2.imread(str(thumbnail_dir / f"{record.id}.jpg"), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(f"no preview for {record.id}; build the index first")
        features[record.id] = describe(gray)

    paintings = [r.id for r in records if r.is_painting]
    others = [r.id for r in records if not r.is_painting]
    found = []
    for i, painting in enumerate(paintings):
        for other in paintings[i + 1 :] + others:
            matches = matching_points(features[painting], features[other])
            if matches >= MIN_MATCHES:
                found.append((painting, other, matches))
    return found


def read_duplicates(path: Path = DUPLICATES_PATH) -> list[tuple[str, str]]:
    with open(path, newline="") as file:
        return [(row["painting"], row["same_as"]) for row in csv.DictReader(file)]


if __name__ == "__main__":
    duplicates = find_duplicates()
    with open(DUPLICATES_PATH, "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["painting", "same_as", "matching_points"])
        writer.writerows(duplicates)
    print(f"Found {len(duplicates)} pairs that show the same artwork")

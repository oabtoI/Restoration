"""Keep what a person approved and rejected on each painting, to learn from it later.

Everything stays on this computer, in `data/approvals`, with a small copy of each photo. Reviewing
the same photo again replaces its earlier review. The real damaged paintings that we test on are
never saved, because learning from them would make the test worthless.
"""

import io
import json
import zlib
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

import cv2
import numpy as np
from PIL import Image

from restoration.approvals.describe import NAMES
from restoration.approvals.learn import Taste
from restoration.second_look.strokes import SIDE

REPOSITORY = Path(__file__).parents[3]  # not the folder that the app was started from
FOLDER = REPOSITORY / "data" / "approvals"
TEST_LIST = REPOSITORY / "splits" / "real_damage.json"
PAINTING = 10.0  # one reviewed painting pulls as hard as this many answers
# How much a mark counts if the person didn't click it or its group: an app suggestion that was
# accepted, or part of "Say the rest isn't damage". No answer at all is a weak "no" in the same way.
WEAK = 0.2
YES, NO, NO_ANSWER = 1, 0, -1
NEITHER = -2  # approved, but then mostly trimmed away, so it teaches nothing


@dataclass(frozen=True)
class Review:
    """The answers for one painting. The arrays have one row or number for each mark."""

    fingerprint: str  # SHA-256 of the photo's file
    name: str
    level: str
    features: np.ndarray
    kinds: np.ndarray
    answers: np.ndarray  # YES, NO, NO_ANSWER or NEITHER
    clicked: np.ndarray  # True where the person gave the answer by clicking the mark or its group
    ids: np.ndarray  # the numbers of the marks in `where`
    where: np.ndarray  # height x width, the number of the mark at each pixel
    final: np.ndarray  # height x width, True on what was filled in, after every correction by hand
    unsure: np.ndarray  # height x width, True on pieces of an approved mark that got no answer

    @property
    def answered(self) -> np.ndarray:
        return np.isin(self.answers, (YES, NO))


def is_test_painting(fingerprint: str) -> bool:
    """Any painting might be one if the list is missing, which it is without the repository."""
    if not TEST_LIST.exists():
        return True
    listed = json.loads(TEST_LIST.read_text(encoding="utf-8"))["paintings"]
    return fingerprint in {p["sha256"] for p in listed}


def save_review(review: Review, photo: np.ndarray, folder: Path | None = None) -> None:
    if is_test_painting(review.fingerprint):
        raise ValueError("this painting is only for testing")
    folder = folder or FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    scale = min(1.0, SIDE / max(photo.shape[:2]))
    size = tuple(max(1, round(n * scale)) for n in photo.shape[1::-1])
    small = cv2.resize(photo, size, interpolation=cv2.INTER_AREA)
    picture = io.BytesIO()
    Image.fromarray(small).save(picture, "JPEG", quality=95)
    parts = {**vars(review), "names": np.array(NAMES)}
    for name in ("where", "final", "unsure"):
        layer = parts[name].astype(np.int32)
        parts[name] = cv2.resize(layer, size, interpolation=cv2.INTER_NEAREST)
    parts |= {name: parts[name] > 0 for name in ("final", "unsure")}
    parts["photo"] = np.frombuffer(picture.getvalue(), np.uint8)
    path = folder / f"{review.fingerprint[:16]}.npz"
    unfinished = path.with_suffix(".part")
    with unfinished.open("wb") as file:
        np.savez_compressed(file, **parts)
    unfinished.replace(path)


def read_reviews(folder: Path | None = None) -> list[Review]:
    """Every saved review whose marks were described in the way the app does it now."""
    reviews = []
    for path in sorted((folder or FOLDER).glob("*.npz")):
        try:
            with np.load(path) as saved:
                if saved["names"].tolist() != list(NAMES):
                    continue
                parts = {n: saved[n] for n in Review.__dataclass_fields__}
        except (KeyError, ValueError, OSError, EOFError, BadZipFile, zlib.error):
            continue  # damaged, or from an older version. It must not keep a photo from opening
        for name in ("fingerprint", "name", "level"):
            parts[name] = str(parts[name])
        reviews.append(Review(**parts))
    return reviews


def saved_files(folder: Path | None = None) -> list[Path]:
    """Everything kept to learn from, even if it can't be read or was never finished."""
    return [p for end in ("npz", "part") for p in (folder or FOLDER).glob(f"*.{end}")]


def forget_reviews(folder: Path | None = None) -> None:
    for path in saved_files(folder):
        path.unlink()


def learn_from(taste: Taste, reviews: list[Review], but_not: str = "") -> Taste:
    """The taste of a person after their reviews, leaving out the painting `but_not`."""
    rows = []
    for review in reviews:
        if review.fingerprint == but_not or not review.answered.any():
            continue
        use = review.answers != NEITHER
        strength = np.where(review.clicked & review.answered, 1.0, WEAK)[use]
        strength *= PAINTING / len(strength)  # every painting counts the same
        rows.append((review.features[use], review.answers[use] == YES, strength))
    if not rows:
        return taste
    return taste.after(*(np.concatenate(part) for part in zip(*rows, strict=True)))


def spread_out(groups: list[list[int]], answered: set[int]) -> dict[int, float]:
    """How much each answer counts. One click on a group of n marks counts as the root of n."""
    strength = {}
    for group in groups:
        now = [n for n in group if n in answered]
        strength |= dict.fromkeys(now, len(now) ** -0.5 if now else 0)
    return strength

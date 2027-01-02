"""Rebuild lost hair, or another lost part, in a few versions, for a person to pick from.

The versions are painted on Kaggle, because the model needs a large GPU. The app writes a notebook
that holds the part of the photo around it, and later opens the file the notebook makes.

The app decides by itself which losses the usual fill can't do well, such as half a face, and offers
versions of those. The person never has to know that there are two kinds of fill.
"""

import traceback
from dataclasses import dataclass, replace

import numpy as np

from restoration.app.analyse import LEVELS, WORN_EDGE, Analysis, Marks
from restoration.app.report import Decision, Rebuild
from restoration.repair.record import How, Repair, recorded
from restoration.repair.restore import restore
from restoration.style.choose import Face, find_faces, for_the_painter, whole_face
from restoration.style.holes import large_losses
from restoration.style.notebook import notebook
from restoration.style.versions import (
    HAIR_KIND,
    MOST,
    PART_KIND,
    Job,
    fit_in,
    make_job,
    make_part_job,
    read_job,
    unpack,
)

LONGEST_LOOK = 200  # characters


@dataclass(frozen=True)
class Versions:
    job: Job
    before: np.ndarray  # the part of the painting that was sent
    pictures: list[np.ndarray]  # the same part, once for each version
    picked: int = 0  # 0 keeps the original

    def pick(self, n: int) -> "Versions":
        return replace(self, picked=n)

    def close_up(self, n: int) -> np.ndarray:
        return self.pictures[n - 1] if n else self.before


def ask_for_versions(
    fingerprint: str,
    photo: np.ndarray,
    analysis: Analysis,
    repaired: Decision | None,
    hair: np.ndarray,
    hairline: np.ndarray,
    look: str,
    count: int,
    kind: str = HAIR_KIND,
) -> bytes:
    """A notebook that paints the versions.

    `hair` is what a person marked. If `kind` isn't hair, that is an outline around one part, and
    only what the repair had to fill inside it is painted again.
    """
    look = " ".join(look.split()).rstrip(".")
    if not hair.any():
        raise ValueError("Mark the lost part first")
    if kind == HAIR_KIND and not look:
        raise ValueError("Describe the hair first")
    if len(look) > LONGEST_LOOK:
        raise ValueError(f"Describe it in at most {LONGEST_LOOK} letters")
    if not 1 <= count <= MOST:
        raise ValueError(f"Ask for 1 to {MOST} versions")
    if kind == PART_KIND:
        lost = lost_inside(photo, repaired, hair)
        now = photo if repaired is None else repaired.repair.picture
        if repaired is None or not (repaired.repair.how[lost] == How.FILLED).all():
            now = restore(now, lost).picture  # so that the model isn't shown the damage
        view = whole_face(now, lost, faces_in)
        job = make_part_job(now, lost, hair, look, count, fingerprint, view)
        return notebook(job.files(), count, "the lost part")
    base = _base(photo, repaired, hair)
    from restoration.style.recover import recover  # slow to import, and only needed here

    shown = recover(base, hair).picture
    good = healthy(analysis)
    job = make_job(shown, hair, hairline, good, look, count, fingerprint, guided=True)
    return notebook(job.files(), count)


def open_versions(
    data: bytes,
    fingerprint: str,
    photo: np.ndarray,
    analysis: Analysis,
    repaired: Decision | None,
    say=lambda done, total: None,
) -> Versions:
    files = unpack(data)
    job = read_job(files)
    if job.fingerprint != fingerprint or job.size != photo.shape[1::-1]:
        raise ValueError("these versions were made for another photo, so open that photo first")
    hair = np.zeros(photo.shape[:2], bool)
    hair[job.view] = job.hair
    base = _base(photo, repaired, hair if job.kind == HAIR_KIND else np.zeros_like(hair))
    part = base[job.view]
    return Versions(job, part, fit_in(job, files, part, healthy(analysis)[job.view], say))


def add_hair(
    photo: np.ndarray, analysis: Analysis, repaired: Decision | None, versions: Versions | None
) -> Decision | None:
    """The repair with the picked version on top. The same repair if the original was kept."""
    if versions is None or not versions.picked:
        return repaired
    if repaired is None:
        nothing = np.zeros(photo.shape[:2], np.uint8)
        marks = Marks([], nothing.astype(np.int32))  # nobody has answered any
        repaired = Decision(None, marks, frozenset(), nothing > 0, Repair(photo, nothing))
    job = versions.job
    where = job.hair | job.hairline
    picture, how = repaired.repair.picture.copy(), np.zeros(photo.shape[:2], np.uint8)
    picture[job.view][where] = versions.close_up(versions.picked)[where]
    how[job.view][where] = How.REBUILT
    return replace(
        repaired,
        repair=repaired.repair.then(recorded(repaired.repair.picture, picture, how)),
        rebuild=Rebuild(
            job.look,
            versions.picked,
            len(versions.pictures),
            bool(job.hairline.any()),
            hair=job.kind == HAIR_KIND,
        ),
    )


def faces_in(picture: np.ndarray) -> list[Face]:
    """The faces in the picture. None if the finder can't be downloaded, so the app still works."""
    try:
        return find_faces(picture)
    except Exception:  # noqa: BLE001 - a repair must not fail because of this extra
        traceback.print_exc()
        return []


def missing_face(repaired: Decision) -> np.ndarray | None:
    """The filled losses of the face that lost the most, if one lost a good share of itself.

    The usual fill smears a face, so these are worth painting in a few versions.
    """
    picture = repaired.repair.picture
    filled = repaired.repair.how == How.FILLED
    lost = filled & large_losses(filled)
    if not lost.any():
        return None
    choices = [for_the_painter(picture, lost, lambda _, f=face: [f]) for face in faces_in(picture)]
    worst = max(choices, key=np.count_nonzero, default=None)
    return worst if worst is not None and worst.any() else None


def lost_inside(photo: np.ndarray, repaired: Decision | None, outline: np.ndarray) -> np.ndarray:
    """The large losses inside an outline. All of it, if the repair filled nothing there.

    The usual fill is better at specks and scratches, so those are left as they are.
    """
    if repaired is None:
        return outline
    filled = (repaired.repair.how == How.FILLED) & outline
    large = filled & large_losses(filled)
    if large.any():
        return large
    return filled if filled.any() else outline


def healthy(analysis: Analysis) -> np.ndarray:
    """Paint with no suspected damage, to copy the softness and grain from."""
    good = analysis.levels[LEVELS[-1]].map == 0
    return good if analysis.wear is None else good & (analysis.wear.strength < WORN_EDGE)


def _base(photo: np.ndarray, repaired: Decision | None, hair: np.ndarray) -> np.ndarray:
    """The painting as it is now, but with the original hair: its light and dark guide the model."""
    if repaired is None:
        return photo
    return np.where(hair[..., None], photo, repaired.repair.picture)

"""Rebuild lost hair, or another lost part, in a few versions, for a person to pick from.

The versions are painted on Kaggle, because the model needs a large GPU. The app writes a notebook
that holds the part of the photo around it, and later opens the file the notebook makes.
"""

from dataclasses import dataclass, replace

import numpy as np

from restoration.app.analyse import LEVELS, WORN_EDGE, Analysis
from restoration.app.report import Decision, Rebuild
from restoration.repair.record import How, Repair, recorded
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
        job = make_part_job(now, lost, hair, look, count, fingerprint)
        return notebook(job.files(), count, "the lost part")
    base = _base(photo, repaired, hair)
    job = make_job(base, hair, hairline, healthy(analysis), look, count, fingerprint)
    return notebook(job.files(), count)


def open_versions(
    data: bytes,
    fingerprint: str,
    photo: np.ndarray,
    analysis: Analysis,
    repaired: Decision | None,
) -> Versions:
    files = unpack(data)
    job = read_job(files)
    if job.fingerprint != fingerprint or job.size != photo.shape[1::-1]:
        raise ValueError("these versions were made for another photo, so open that photo first")
    hair = np.zeros(photo.shape[:2], bool)
    hair[job.view] = job.hair
    base = _base(photo, repaired, hair if job.kind == HAIR_KIND else np.zeros_like(hair))
    part = base[job.view]
    return Versions(job, part, fit_in(job, files, part, healthy(analysis)[job.view]))


def add_hair(
    photo: np.ndarray, analysis: Analysis, repaired: Decision | None, versions: Versions | None
) -> Decision | None:
    """The repair with the picked version on top. The same repair if the original was kept."""
    if versions is None or not versions.picked:
        return repaired
    if repaired is None:
        nothing = np.zeros(photo.shape[:2], np.uint8)
        marks = analysis.levels[LEVELS[0]]
        repaired = Decision(LEVELS[0], marks, frozenset(), nothing > 0, Repair(photo, nothing))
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

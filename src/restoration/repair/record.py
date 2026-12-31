"""Say how every repaired pixel got its new colour, and whether that colour is a guess.

A repair returns its picture together with `how`, a map holding one `How` for each pixel. To add a
new kind of repair, add its methods to `How` and `METHODS`, and write them into the map as you
change pixels. The app's change map and report then include it without further work.

Recovered means worked out from paint that still shows in the photo at that very spot. Everything
else is guessed. If a pixel mixes the two, however slightly, record it as guessed.
"""

from dataclasses import dataclass
from enum import IntEnum

import numpy as np

UNTOUCHED, RECOVERED, GUESSED = 0, 1, 2


class How(IntEnum):
    UNTOUCHED = 0
    HAZE_LIFTED = 1
    FILLED = 2
    WORN_CALMED = 3
    WORN_RECOLOURED = 4
    REBUILT = 5


@dataclass(frozen=True)
class Method:
    name: str  # both are shown to people, so keep them plain
    based_on: str
    guessed: bool


METHODS = {
    How.HAZE_LIFTED: Method(
        "White haze lifted",
        "The paint still showing through the haze at the same spot. How thick the haze is was "
        "estimated by a model, so the colours are approximate.",
        guessed=False,
    ),
    How.FILLED: Method(
        "Painted in",
        "The look of the paint around it. The app can't know what was really there. It uses LaMa, "
        "a general model for filling holes in pictures, which wasn't trained for paintings.",
        guessed=True,
    ),
    How.WORN_CALMED: Method(
        "Worn surface smoothed",
        "The paint at the same spot. Only its roughness changed, to match sound paint elsewhere.",
        guessed=False,
    ),
    How.WORN_RECOLOURED: Method(
        "Worn paint recoloured",
        "The light and dark still showing at the same spot, with colour taken from similar clean "
        "paint in this painting. A model judged what is similar and how worn it was.",
        guessed=True,
    ),
    How.REBUILT: Method(
        "Lost part rebuilt",
        "The paint around it, any light and dark that still showed, and any description a person "
        "typed. An AI painting model invented what is here, and a person picked this version. It "
        "isn't the artist's work.",
        guessed=True,
    ),
}


@dataclass(frozen=True)
class Repair:
    picture: np.ndarray
    how: np.ndarray  # height x width, one How for each pixel

    def certainty(self) -> np.ndarray:
        """UNTOUCHED, RECOVERED or GUESSED for each pixel."""
        table = np.zeros(256, np.uint8)
        for how, method in METHODS.items():
            table[how] = GUESSED if method.guessed else RECOVERED
        return table[self.how]

    def then(self, later: "Repair") -> "Repair":
        """Add a repair that started from this one's picture. Guesses stay guesses."""
        guess = (self.certainty() == GUESSED) & (later.certainty() == RECOVERED)
        keep = guess | (later.how == How.UNTOUCHED)
        return Repair(later.picture, np.where(keep, self.how, later.how))


def recorded(photo: np.ndarray, picture: np.ndarray, how: np.ndarray) -> Repair:
    """Finish a repair. Any change without a record is undone, so the record is always complete."""
    unknown = set(np.unique(how).tolist()) - {How.UNTOUCHED, *METHODS}
    if unknown:
        raise ValueError(f"these repair methods are not described in METHODS: {sorted(unknown)}")
    picture, how = picture.copy(), how.astype(np.uint8)
    untouched = how == How.UNTOUCHED
    picture[untouched] = photo[untouched]
    # A guess that happens to match the photo is still a guess. Recovering nothing is no change.
    repair = Repair(picture, how)
    how[(repair.certainty() == RECOVERED) & (picture == photo).all(axis=2)] = How.UNTOUCHED
    return repair

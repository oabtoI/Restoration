"""How old varnish changes a photo's colours, and how to undo it.

Light passes through the varnish twice: on its way to the paint and back. Old varnish swallows blue
most, some green and little red, and also scatters a little light of its own, which looks like haze.
Working on light itself (linear RGB, 0 to 1), for each colour channel:

    seen = haze * HAZE_COLOUR + (1 - haze) * exp(-depth * swallowed) * paint

`swallowed` is 1 for blue by definition. This is a simplification: it uses three channels, not the
full spectrum, and one varnish for the whole picture.
"""

from dataclasses import dataclass

import cv2
import numpy as np

HAZE_COLOUR = np.array([1.0, 0.95, 0.8], np.float32)


@dataclass(frozen=True)
class Varnish:
    depth: float  # how much blue is swallowed: 0 is none, 1 leaves about a third of it
    red: float = 0.12  # how much red is swallowed, compared with blue
    green: float = 0.38
    haze: float = 0.0

    @property
    def swallowed(self) -> np.ndarray:
        return np.array([self.red, self.green, 1.0], np.float32)

    def scaled(self, strength: float) -> "Varnish":
        """The same varnish, thinner. This is what the strength slider changes."""
        return Varnish(self.depth * strength, self.red, self.green, self.haze * strength)


NO_VARNISH = Varnish(0.0)


def to_light(image: np.ndarray) -> np.ndarray:
    """sRGB, 0 to 255, to linear light, 0 to 1."""
    x = image.astype(np.float32) / 255
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def to_srgb(light: np.ndarray) -> np.ndarray:
    x = np.clip(light, 0, 1)
    x = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-8) ** (1 / 2.4) - 0.055)
    return (x * 255).round().astype(np.uint8)


def random_varnish(rng: np.random.Generator, depth: float | None = None) -> Varnish:
    """A believable varnish. Leave out `depth` for anything from almost none to very yellow."""
    if depth is None:
        depth = rng.uniform(0.05, 1.8)
    haze = rng.uniform(0, 0.03) * min(1.0, depth / 0.6)
    return Varnish(depth, rng.uniform(0.04, 0.2), rng.uniform(0.25, 0.5), haze)


def uneven(shape: tuple[int, int], rng: np.random.Generator, amount: float = 0.2) -> np.ndarray:
    """A smooth map around 1, because real varnish is thicker in some places."""
    coarse = rng.normal(0, amount, (4, 4)).astype(np.float32)
    field = cv2.resize(coarse, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)
    return np.clip(1 + field, 0.3, 1.7)


def add_varnish(
    image: np.ndarray, varnish: Varnish, thickness: np.ndarray | None = None
) -> np.ndarray:
    """What the painting would look like under this varnish."""
    depth = varnish.depth if thickness is None else varnish.depth * thickness[..., None]
    seen = to_light(image) * np.exp(-depth * varnish.swallowed)
    return to_srgb(varnish.haze * HAZE_COLOUR + (1 - varnish.haze) * seen)


def remove_varnish(image: np.ndarray, varnish: Varnish, strength: float = 1.0) -> np.ndarray:
    """Undo a varnish. A strength of 0 returns the photo exactly as it was."""
    if strength == 0 or varnish.depth == varnish.haze == 0:
        return image.copy()
    thinner = varnish.scaled(strength)
    paint = (to_light(image) - thinner.haze * HAZE_COLOUR) / (1 - thinner.haze)
    return to_srgb(paint * np.exp(thinner.depth * thinner.swallowed))


def to_lab(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def colour_error(a: np.ndarray, b: np.ndarray) -> float:
    """Average Delta E 2000 between two pictures. Around 1 is barely visible side by side."""
    return float(delta_e(to_lab(a), to_lab(b)).mean())


def delta_e(lab_a: np.ndarray, lab_b: np.ndarray) -> np.ndarray:
    """Delta E 2000, the standard measure of how different two colours look."""
    la, aa, ba = np.moveaxis(lab_a.astype(np.float64), -1, 0)
    lb, ab, bb = np.moveaxis(lab_b.astype(np.float64), -1, 0)
    mean_chroma = (np.hypot(aa, ba) + np.hypot(ab, bb)) / 2
    g = 0.5 * (1 - np.sqrt(mean_chroma**7 / (mean_chroma**7 + 25.0**7)))
    aa, ab = aa * (1 + g), ab * (1 + g)
    ca, cb = np.hypot(aa, ba), np.hypot(ab, bb)
    ha, hb = np.degrees(np.arctan2(ba, aa)) % 360, np.degrees(np.arctan2(bb, ab)) % 360
    grey = ca * cb == 0
    turn = (hb - ha + 180) % 360 - 180
    turn = np.where((hb - ha == 180) & ~grey, 180, turn)
    turn = np.where(grey, 0, turn)
    d_hue = 2 * np.sqrt(ca * cb) * np.sin(np.radians(turn / 2))
    d_light, d_chroma = lb - la, cb - ca
    light, chroma = (la + lb) / 2, (ca + cb) / 2
    far = np.abs(ha - hb) > 180
    hue = np.where(grey, ha + hb, np.where(far, (ha + hb + 360) / 2 % 360, (ha + hb) / 2))
    t = (
        1
        - 0.17 * np.cos(np.radians(hue - 30))
        + 0.24 * np.cos(np.radians(2 * hue))
        + 0.32 * np.cos(np.radians(3 * hue + 6))
        - 0.20 * np.cos(np.radians(4 * hue - 63))
    )
    s_light = 1 + 0.015 * (light - 50) ** 2 / np.sqrt(20 + (light - 50) ** 2)
    s_chroma, s_hue = 1 + 0.045 * chroma, 1 + 0.015 * chroma * t
    twist = 30 * np.exp(-(((hue - 275) / 25) ** 2))
    r = -2 * np.sqrt(chroma**7 / (chroma**7 + 25.0**7)) * np.sin(np.radians(2 * twist))
    x, y, z = d_light / s_light, d_chroma / s_chroma, d_hue / s_hue
    return np.sqrt(np.maximum(x**2 + y**2 + z**2 + r * y * z, 0))

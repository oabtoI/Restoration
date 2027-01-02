"""A map of what a repair changed, and a report of what was suggested, approved and changed.

The report is one HTML file with its pictures inside, so it can be kept, printed or sent by itself.
"""

import base64
import hashlib
import io
from dataclasses import dataclass
from datetime import datetime
from html import escape

import cv2
import numpy as np
from PIL import Image

from restoration.app.analyse import FADED, PAINTED, WORN, Mark, Marks
from restoration.app.pictures import encode, for_screen, shown_size, shrink_map
from restoration.repair.record import GUESSED, METHODS, RECOVERED, How, Repair
from restoration.varnish.colour import Varnish, remove_varnish

# Blue and orange stay apart for people with any common kind of colour blindness.
COLOURS = {RECOVERED: (0, 114, 178), GUESSED: (230, 97, 0)}
KINDS = {
    "missing_paint": ("Missing paint", (255, 90, 79)),
    "thin_lines": ("Cracks and scratches", (255, 194, 71)),
    "specks": ("Specks", (79, 195, 255)),
    PAINTED: ("Might be painted", (186, 230, 60)),
    FADED: ("Faded patches", (95, 224, 160)),
    WORN: ("Worn paint", (255, 154, 213)),
}
OTHER_COLOUR = (192, 139, 255)


@dataclass(frozen=True)
class Original:
    """The file as it was opened, so that anyone can check they have the same one."""

    name: str
    size: tuple[int, int]
    fingerprint: str  # SHA-256 of the whole file

    @classmethod
    def of(cls, data: bytes, name: str) -> "Original":
        photo = Image.open(io.BytesIO(data))
        turned = photo.getexif().get(0x0112, 1) >= 5  # stored on its side
        size = photo.size[::-1] if turned else photo.size
        return cls(name, size, hashlib.sha256(data).hexdigest())


@dataclass(frozen=True)
class Rebuild:
    """The version of lost hair, or of another lost part, that a person picked."""

    look: str  # their description of it, which can be empty for a part
    picked: int  # from 1
    offered: int
    hairline: bool  # True if a strip of skin beside the hair was repainted too
    hair: bool = True  # False for any other part


@dataclass(frozen=True)
class Decision:
    """What a person approved, and the repair that was made from it."""

    level: str | None  # None if nothing was repaired, and only a lost part was rebuilt
    marks: Marks
    approved: frozenset[int]
    by_hand: np.ndarray  # True where a person added damage that no mark covered
    repair: Repair
    left_out: np.ndarray | None = None  # True where a person trimmed a mark
    rebuild: Rebuild | None = None
    sound: np.ndarray | None = None  # True on paint a person said is still there, in large marks


def shares(repair: Repair) -> dict[str, float]:
    """How much of the photo was left alone, recovered and guessed, from 0 to 1."""
    count = np.bincount(repair.certainty().ravel(), minlength=3) / repair.how.size
    return dict(zip(("same", "recovered", "guessed"), count.tolist(), strict=True))


def change_map(photo: np.ndarray, repair: Repair) -> np.ndarray:
    """The changed areas at full size over a pale copy of the photo, with a key underneath."""
    return np.vstack([_tinted(photo, repair.certainty()), _key(photo.shape[1])])


def _tinted(photo: np.ndarray, certainty: np.ndarray) -> np.ndarray:
    grey = cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY)
    result = np.repeat((165 + grey * 0.35).astype(np.uint8)[..., None], 3, axis=2)
    for value, colour in COLOURS.items():
        result[certainty == value] = colour
    return result


def _key(width: int) -> np.ndarray:
    lines = {RECOVERED: "Recovered from paint that still shows", GUESSED: "Guessed"}
    font, wanted = cv2.FONT_HERSHEY_SIMPLEX, width * 0.8
    longest = cv2.getTextSize(lines[RECOVERED], font, 1, 2)[0][0]
    scale = min(wanted / longest, max(0.4, width / 1600))
    row = max(12, round(44 * scale))
    key = np.full((row * len(lines) + row // 2, width, 3), 255, np.uint8)
    for number, (value, text) in enumerate(lines.items()):
        top = row // 4 + number * row
        key[top + row // 6 : top + row - row // 6, row // 3 : row] = COLOURS[value]
        place = (row + row // 3, top + round(row * 0.72))
        thick = max(1, round(2 * scale))
        cv2.putText(key, text, place, font, scale, (20, 20, 20), thick, cv2.LINE_AA)
    return key


def report(
    photo: np.ndarray,
    original: Original,
    decision: Decision | None,
    varnish: Varnish,
    strength: float,
) -> str:
    """The whole report as a page. `strength` is how much of the yellowing was removed."""
    after = photo if decision is None else decision.repair.picture
    after = remove_varnish(after, varnish, strength)
    parts = [_summary(decision, strength), _photo_facts(photo, original)]
    pictures = [("Before", for_screen(photo))]
    answered = decision is not None and decision.level is not None
    if answered:
        caption = "What was suggested. Solid marks were approved, faint ones weren't"
        pictures.append((caption, _marks(photo, decision)))
    if decision is not None:
        caption = "What changed. Blue was recovered, orange was guessed"
        pictures.append((caption, _changes(photo, decision)))
    pictures.append(("After", for_screen(after)))
    parts.append("<h2>Pictures</h2><div class=pictures>")
    parts += [
        f'<figure><img alt="" src="data:image/jpeg;base64,{base64.b64encode(data).decode()}">'
        f"<figcaption>{escape(caption)}.</figcaption></figure>"
        for caption, data in pictures
    ]
    parts.append("</div>")
    if decision is not None:
        parts += [_methods(decision.repair), _rebuild(decision.rebuild)]
    if answered:
        parts.append(_decisions(decision))
    parts += [_varnish(strength), LIMITS]
    if answered:
        parts.append(_every_mark(decision))
    now = datetime.now().astimezone()
    made = f"Made on {now.day} {now:%B %Y at %H:%M} ({now.tzname()})"
    return PAGE.replace("{made}", escape(made)).replace("{body}", "\n".join(parts))


def _changes(photo: np.ndarray, decision: Decision) -> bytes:
    small = cv2.resize(photo, shown_size(photo), interpolation=cv2.INTER_AREA)
    return encode(_tinted(small, shrink_map(decision.repair.certainty().astype(np.int32))), ".jpg")


def _marks(photo: np.ndarray, decision: Decision) -> bytes:
    small = cv2.resize(photo, shown_size(photo), interpolation=cv2.INTER_AREA).astype(np.float32)
    marks = decision.marks
    where = shrink_map(marks.map, marks.background())
    size = max((m.id for m in marks.marks), default=0) + 1
    colours, solid = np.zeros((size, 3), np.float32), np.zeros((size, 1), np.float32)
    for m in marks.marks:
        colours[m.id] = _kind(m.kind)[1]
        solid[m.id] = 0.85 if m.id in decision.approved else 0.35
    if decision.left_out is not None:
        trimmed = shrink_map(decision.left_out.astype(np.int32)) > 0
        where = np.where(trimmed, 0, where)
    if decision.sound is not None:
        where = np.where(shrink_map(decision.sound.astype(np.int32)) > 0, 0, where)
    by_hand = shrink_map(decision.by_hand.astype(np.int32)) > 0
    colour, share = colours[where], solid[where]
    colour[by_hand], share[by_hand] = OTHER_COLOUR, 0.85
    return encode((small * (1 - share) + colour * share).round().astype(np.uint8), ".jpg")


def _kind(kind: str) -> tuple[str, tuple[int, int, int]]:
    return KINDS.get(kind, (kind.replace("_", " ").capitalize(), OTHER_COLOUR))


def percent(share: float) -> str:
    if share == 0 or share == 1:
        return f"{share:.0%}"
    if share < 0.001:
        return "under 0.1%"
    return "over 99.9%" if share > 0.999 else f"{share:.1%}"


def _table(head: list[str], rows: list[list[str]]) -> str:
    """Cells are escaped here, so give plain text."""
    top = "".join(f"<th>{escape(h)}</th>" for h in head)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(cell)}</td>" for cell in row) + "</tr>" for row in rows
    )
    return f"<table><thead><tr>{top}</tr></thead><tbody>{body}</tbody></table>"


def _summary(decision: Decision | None, strength: float) -> str:
    if decision is None:
        text = "<p>No damage was repaired.</p>"
    else:
        share = shares(decision.repair)
        text = (
            "<ul class=shares>"
            f"<li><b>{percent(share['same'])}</b> of the photo was not repaired</li>"
            f"<li class=recovered><b>{percent(share['recovered'])}</b> was recovered: worked out "
            "from paint that still shows in the photo</li>"
            f"<li class=guessed><b>{percent(share['guessed'])}</b> was guessed: the app can't "
            "know what was there</li></ul>"
        )
    if strength:
        text += (
            "<p>The yellowing was also reduced, which changed the colours of the whole picture. "
            "The figures and the change map don't count that.</p>"
        )
    return "<h2>In short</h2>" + text


def _photo_facts(photo: np.ndarray, original: Original) -> str:
    height, width = photo.shape[:2]
    rows = [
        ["File", original.name or "Not recorded"],
        ["Size", "{} x {} pixels".format(*original.size)],
        ["Fingerprint (SHA-256)", original.fingerprint],
    ]
    if (width, height) != tuple(original.size):
        rows.append(["Worked on", f"A copy shrunk to {width} x {height} pixels"])
    return (
        "<h2>The original photo</h2><p>The app never changes the original file. The fingerprint "
        "shows whether a file is exactly the one that was opened.</p><div class=facts>"
        + _table(["", ""], rows)
        + "</div>"
    )


def _methods(repair: Repair) -> str:
    counts = np.bincount(repair.how.ravel(), minlength=256) / repair.how.size
    rows = [
        [m.name, "Guessed" if m.guessed else "Recovered", percent(counts[how]), m.based_on]
        for how, m in METHODS.items()
        if counts[how]
    ]
    head = ["What was done", "How sure", "Share of photo", "Based on"]
    return "<h2>How the changes were made</h2>" + (
        _table(head, rows) if rows else "<p>Nothing changed.</p>"
    )


def _rebuild(rebuild: Rebuild | None) -> str:
    if rebuild is None:
        return ""
    strip = (
        " A thin strip of skin along the hairline was repainted too." if rebuild.hairline else ""
    )
    title, was = (
        ("Rebuilt hair", "The hair was too worn to recover")
        if rebuild.hair
        else ("Rebuilt part", "Part of the painting was lost")
    )
    source = "the paint around it"
    if rebuild.look:
        source = f"this description, which a person typed: <q>{escape(rebuild.look)}</q>"
    return (
        f"<h2>{title}</h2><p>{was}, so an AI painting model (FLUX.2 klein 4B) invented it from "
        f"{source}.{strip}</p>"
        f"<p>A person was shown {rebuild.offered} version{'s' * (rebuild.offered != 1)} and the "
        f"original, and picked version {rebuild.picked}. Other versions were just as possible, so "
        "this part says nothing about how the painting really looked.</p>"
    )


def _decisions(decision: Decision) -> str:
    rows = []
    for kind in dict.fromkeys([*KINDS, *(m.kind for m in decision.marks.marks)]):
        marks = [m for m in decision.marks.marks if m.kind == kind]
        yes = sum(m.id in decision.approved for m in marks)
        rows.append([_kind(kind)[0], str(len(marks)), str(yes), str(len(marks) - yes)])
    by_hand = decision.by_hand.mean()
    trimmed = 0 if decision.left_out is None else decision.left_out.mean()
    sound = 0 if decision.sound is None else decision.sound.mean()
    shown = [_kind(kind) for kind in dict.fromkeys(m.kind for m in decision.marks.marks)]
    if by_hand:
        shown.append(("Added by hand", OTHER_COLOUR))
    key = "".join(
        f'<span><i style="background:rgb{colour}"></i>{escape(name)}</span>'
        for name, colour in shown
    )
    return (
        "<h2>What was suggested and approved</h2>"
        f"<p>The app looked for damage on its {escape(decision.level.capitalize())} setting. "
        "A person chose what to repair. In the picture of what was suggested, the colours are:</p>"
        f"<p class=key>{key}</p>"
        + _table(["Kind of damage", "Suggested", "Approved", "Not approved"], rows)
        + (f"<p>Added by hand: {percent(by_hand)} of the photo.</p>" if by_hand else "")
        + (
            f"<p>Trimmed from the marks by hand: {percent(trimmed)} of the photo.</p>"
            if trimmed
            else ""
        )
        + (
            f"<p>Left alone inside large marks: {percent(sound)} of the photo. The person said "
            "the paint there is not gone, so only small spots were repaired.</p>"
            if sound
            else ""
        )
    )


def _varnish(strength: float) -> str:
    if not strength:
        return "<h2>Yellowed varnish</h2><p>Left as it was.</p>"
    return (
        f"<h2>Yellowed varnish</h2><p>Reduced, at {strength:.0%} of what the app suggested. A "
        "model estimated how yellow the varnish is, and the same colour correction was used on "
        "the whole picture. It is an estimate: old varnish and warm paint can look alike in a "
        "photo.</p>"
    )


def _every_mark(decision: Decision) -> str:
    marks, certainty = decision.marks, decision.repair.certainty()
    rebuilt, by_hand = decision.repair.how == How.REBUILT, decision.by_hand
    causes = {
        "part of it was rebuilt": rebuilt,
        "part of it was added by hand": by_hand & ~rebuilt,
        "part of it lies in another approved area": ~by_hand & ~rebuilt,
    }
    size = max((m.id for m in marks.marks), default=0) + 1

    def counted(where: np.ndarray) -> np.ndarray:
        numbers = where.ravel().astype(np.int64) * 3 + certainty.ravel()
        return np.bincount(numbers, minlength=size * 3).reshape(-1, 3)

    top = counted(marks.map)
    # Large marks are counted whole, including the parts that lie under other marks.
    layers = {FADED: marks.patches, WORN: marks.worn}
    whole = {kind: counted(layer) for kind, layer in layers.items() if layer is not None}

    # For each layer, the marks that each cause changed something in.
    changed = {why: where & (certainty > 0) for why, where in causes.items()}
    reasons = {
        kind: {why: set(np.unique(layer[where]).tolist()) for why, where in changed.items()}
        for kind, layer in {None: marks.map, **layers}.items()
        if layer is not None
    }

    def row(m: Mark) -> list[str]:
        count = whole.get(m.kind, top)[m.id]
        decided = "Approved" if m.id in decision.approved else "Not approved"
        if m.id not in decision.approved and count[1:].any():
            inside = reasons.get(m.kind, reasons[None])
            decided += ", but " + " and ".join(why for why, ids in inside.items() if m.id in ids)
        left, above, width, height = m.box
        return [
            str(m.id),
            _kind(m.kind)[0],
            f"{left}, {above}",
            f"{width} x {height}",
            f"{m.confidence:.2f}",
            decided,
            percent(count[RECOVERED] / max(1, count.sum())),
            percent(count[GUESSED] / max(1, count.sum())),
        ]

    head = ["No.", "Kind", "From left, top", "Size", "Score", "Decision", "Recovered", "Guessed"]
    return (
        f"<details><summary>Every suggested mark ({len(marks.marks)})</summary>"
        "<p>Places and sizes are in pixels. The score runs from 0 to 1 and says how strongly the "
        "app suspected damage. It is not a probability.</p>"
        + _table(head, [row(m) for m in marks.marks])
        + "</details>"
    )


LIMITS = """<h2>What this report can't tell you</h2>
<ul><li>This is a digital preview made from a photo. The painting itself was not touched.</li>
<li>Guessed areas are believable, but they are not evidence of what the artist painted.</li>
<li>Recovered areas are estimates too. They start from real paint, but colours may be off.</li>
<li>The app misses some damage and sometimes suspects healthy paint.</li>
<li>No conservator has checked this result. Ask one before treating the real painting.</li></ul>"""

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Restoration report</title>
<style>
body { font: 16px/1.5 system-ui, sans-serif; color: #1d1d20; background: #fff; max-width: 900px;
  margin: 0 auto; padding: 32px 20px; }
h1 { margin: 0; } h2 { font-size: 20px; margin: 32px 0 8px; }
table { border-collapse: collapse; width: 100%; font-size: 14.5px; }
th, td { text-align: left; vertical-align: top; padding: 6px 12px 6px 0;
  border-bottom: 1px solid #ddd; }
.facts td { overflow-wrap: anywhere; } details { overflow-x: auto; }
thead:not(:has(th:not(:empty))) { display: none; }
.shares { list-style: none; padding: 0; } .shares li { padding: 2px 0 2px 12px; margin: 6px 0;
  border-left: 6px solid #bbb; }
.shares .recovered { border-color: rgb(0, 114, 178); }
.shares .guessed { border-color: rgb(230, 97, 0); }
.pictures { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 20px; }
figure { margin: 0; break-inside: avoid; } img { width: 100%; }
figcaption, .key { font-size: 14px; }
.key span { margin-right: 18px; } .key i { display: inline-block; width: 12px; height: 12px;
  border-radius: 3px; margin-right: 6px; }
summary { cursor: pointer; font-size: 20px; font-weight: 600; margin-top: 32px; }
@media print { * { print-color-adjust: exact; -webkit-print-color-adjust: exact; } }
</style></head><body>
<h1>Restoration report</h1>
<p>{made}. A digital preview, not a treatment of the real painting.</p>
{body}
</body></html>
"""

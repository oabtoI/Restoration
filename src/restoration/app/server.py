"""The before-and-after app: open a photo, approve the damage, and see it repaired.

    python -m restoration.app.server

Runs only on your own computer. Photos stay in memory and the app never uploads them. To rebuild
lost hair, it can save part of a photo in a notebook, for you to run on Kaggle yourself.
"""

import argparse
import io
import json
import secrets
import threading
import traceback
import webbrowser
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageOps, UnidentifiedImageError

from restoration.app.analyse import LEVELS, WEIGHTS_DIR, Analysis, analyse, describable
from restoration.app.groups import group_marks
from restoration.app.pictures import encode, for_screen, map_for_screen, shown_size
from restoration.app.rebuild import (
    Versions,
    add_hair,
    ask_for_versions,
    missing_face,
    open_versions,
)
from restoration.app.report import Decision, Original, change_map, report, shares
from restoration.approvals.learn import Taste, load_taste
from restoration.approvals.reviews import (
    NEITHER,
    NO,
    NO_ANSWER,
    YES,
    Review,
    forget_reviews,
    is_test_painting,
    learn_from,
    read_reviews,
    save_review,
    saved_files,
    spread_out,
)
from restoration.repair.restore import restore
from restoration.repair.rubbed import repair_worn
from restoration.second_look.flecks import find_spots
from restoration.select.outline import Outliner, load_sam
from restoration.style.versions import HAIR_KIND, PART_KIND
from restoration.varnish.colour import remove_varnish

PAGE = Path(__file__).with_name("page.html")
LONGEST_SIDE = 4000  # bigger photos are shrunk to this, to keep the wait reasonable
BIGGEST_UPLOAD = 200_000_000
BIGGEST_PHOTO = 500_000_000  # pixels, because a small file can unpack to more than fits in memory
SUGGEST = 0.3  # suggest approving a mark that is at least this likely to be damage
PRACTISED = {"missing_paint", "thin_lines"}  # the kinds that `approvals.practise` learned from
SOFT_EDGE = 3  # an outline grows by this many pixels on screen, to cover the soft edge of damage


@dataclass(frozen=True)
class Answers:
    """What a person said about the marks, besides approving some, to learn from."""

    rejected: set[int]
    clicked: set[int]  # answered by hand, not by accepting a suggestion
    unsure: np.ndarray | None = None  # pieces of an approved mark that got no answer, on screen


class Session:
    """The one photo being worked on. Slow steps run in the background, one at a time."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.outlining = threading.Lock()  # one click at a time
        self.clear()

    def clear(self) -> None:
        self.painting = ""  # names the open painting, so that a tab showing another one is refused
        self.outliner: Outliner | None = None
        self.photo: np.ndarray | None = None
        self.analysis: Analysis | None = None
        self.original: Original | None = None
        self.repaired: Decision | None = None  # the last repair, and what was approved for it
        self.taste: Taste | None = None  # learned from every review but the one of this photo
        self.reviewed = 0  # how many paintings it learned from
        self.kinds: set[str] = set()  # the kinds of mark answered in those
        self.saved = False  # whether the answers for this photo were kept to learn from
        self.versions: Versions | None = None  # of a lost part, to pick from
        self.face: np.ndarray | None = None  # what is lost of a face, if it's a lot
        self.busy = False
        self.status, self.error = "", ""

    def outline(self, clicks: list[tuple[float, float, bool]]) -> dict | None:
        """Outline what was clicked, at the size used on screen. None if the photo has changed.

        With no clicks, this only gets ready, so that the first click is quick.
        """
        photo = self.photo
        with self.outlining:
            if self.outliner is None or self.outliner.image is not photo:
                self.outliner = Outliner(load_sam(), photo)
            if not clicks:
                return {}
            width, height = shown_size(photo)
            scale = photo.shape[1] / width, photo.shape[0] / height
            spots = [(x * scale[0], y * scale[1], keep) for x, y, keep in clicks]
            masks, best = self.outliner.outline(spots, (width, height))
        if self.photo is not photo:
            return None
        brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * SOFT_EDGE + 1,) * 2)
        masks = [cv2.dilate(m.astype(np.uint8), brush) > 0 if m.any() else m for m in masks]
        return {
            "choices": [{"runs": to_runs(m), "share": float(m.mean())} for m in masks],
            "best": best,
        }

    @property
    def result(self) -> Decision | None:
        """The last repair, with the version of the hair that was picked, if there is one."""
        return add_hair(self.photo, self.analysis, self.repaired, self.versions)

    def start(self, job, *args) -> bool:
        with self.lock:
            if self.busy:
                return False
            self.busy, self.error = True, ""

        def run() -> None:
            try:
                job(*args)
            except Exception as error:  # noqa: BLE001 - shown to the person instead of vanishing
                traceback.print_exc()
                self.error = str(error) or type(error).__name__
            finally:
                self.busy = False

        threading.Thread(target=run, daemon=True).start()
        return True

    def open_photo(self, data: bytes, name: str, painting: str = "") -> None:
        """Nothing is replaced until all of this has worked. A failure keeps the open painting."""
        self.status = "Opening the photo"
        photo, original = read_photo(data), Original.of(data, name)
        analysis = analyse(photo, say=self.say)
        learned = self.learned(original)
        self.repaired = self.versions = self.face = None
        self.saved = False
        self.photo, self.original, self.analysis = photo, original, analysis
        self.taste, self.reviewed, self.kinds = learned
        self.painting = painting

    def learned(self, original: Original) -> tuple[Taste, int, set[str]]:
        """What the saved reviews teach, how many there are, and the kinds answered in them.

        This photo's own review is left out: its answers come live.
        """
        reviews = [r for r in read_reviews() if r.fingerprint != original.fingerprint]
        taste = learn_from(load_taste(WEIGHTS_DIR / "approvals.npz"), reviews)
        reviews = [r for r in reviews if r.answered.any()]
        # Turning down a kind only along with "the rest" is too little to start guessing about it.
        kinds = {str(k) for r in reviews for k in r.kinds[r.clicked & r.answered]}
        return taste, len(reviews), kinds

    def keep_answers(self, given: Answers) -> None:
        """Save what was approved and rejected for the last repair, to learn from."""
        done, analysis = self.repaired, self.analysis
        marks = describable(done.marks)
        final = done.marks.mask(done.approved)
        if done.left_out is not None:
            final &= ~done.left_out
        if done.sound is not None:
            final &= ~done.sound
        final |= done.by_hand
        ids = np.array([m.id for m in marks], int)
        repaired = np.bincount(done.marks.map[final], minlength=ids.max(initial=0) + 1)
        answers = [
            # An approved mark that was mostly trimmed away says neither yes nor no.
            (YES if repaired[m.id] >= m.area / 2 else NEITHER)
            if m.id in done.approved
            else (NO if m.id in given.rejected else NO_ANSWER)
            for m in marks
        ]
        if done.level not in analysis.described or not (done.approved or given.rejected):
            return
        review = Review(
            fingerprint=self.original.fingerprint,
            name=self.original.name,
            level=done.level,
            features=analysis.described[done.level],
            kinds=np.array([m.kind for m in marks], dtype=str),
            answers=np.array(answers, int),
            clicked=np.isin(ids, list(given.clicked)),
            ids=ids,
            where=np.where(np.isin(done.marks.map, ids), done.marks.map, 0),
            final=final,
            unsure=self.full_size(given.unsure) & ~final,
        )
        save_review(review, self.photo)
        self.saved = True

    def suggest(self, level: str, approved: set[int], rejected: set[int]) -> dict:
        """How likely each mark is to be approved, now that some have an answer."""
        found = self.analysis.levels[level]
        marks, features = describable(found), self.analysis.described.get(level)
        if features is None or not marks:
            return {"chances": {}, "suggest": SUGGEST, "reviewed": self.reviewed}
        answered = approved | rejected
        groups = [g.marks for g in group_marks(found, self.analysis.areas)]
        strength = spread_out(groups, answered)
        rows = [n for n, m in enumerate(marks) if m.id in answered]
        ids = [marks[n].id for n in rows]
        taste = self.taste.after(
            features[rows],
            np.array([i in approved for i in ids]),
            np.array([strength[i] for i in ids]),
        )
        chances = taste.chance(features)
        # The app comes with nothing learned about the other kinds, so a person's answers go first.
        known = PRACTISED | self.kinds | {marks[n].kind for n in rows}
        return {
            "chances": {
                m.id: round(float(c), 3)
                for m, c in zip(marks, chances, strict=True)
                if m.kind in known
            },
            "suggest": SUGGEST,
            "reviewed": self.reviewed,
        }

    def repair(
        self,
        level: str,
        approved: set[int],
        added: np.ndarray | None,
        amount: float = 1.0,
        removed: np.ndarray | None = None,
        answers: Answers | None = None,
        painted: set[int] = frozenset(),
        refused: np.ndarray | None = None,
    ) -> None:
        """`added` and `removed` are what a person drew, at the size used on screen.

        `refused` is the pieces of an approved mark that got no yes, as far as they show. In the
        marks in `painted`, a person said that most of the paint is still there.
        """
        self.say("Repairing")
        marks = self.analysis.levels[level]
        refused = self.full_size(refused)
        mask, faded = marks.mask(approved), marks.faded(approved, refused)
        worn = marks.worn_paint(approved, refused)
        by_hand, left_out = self.full_size(added), self.full_size(removed)
        sound = np.zeros(mask.shape, bool)
        if painted & approved:
            sound = marks.still_painted(painted & approved, find_spots(self.photo)) & mask
        mask = mask & ~left_out & ~sound | by_hand
        faded &= ~left_out
        worn &= ~left_out
        photo, wear = self.photo, self.analysis.wear
        first = None
        if wear is not None and worn.any():
            # Worn paint comes first, so that holes in it are filled from repaired paint.
            self.say("Repairing worn paint")
            avoid = mask | faded
            first = repair_worn(photo, worn, wear.strength, wear.features, avoid, amount)
            photo = first.picture
        repair = restore(
            photo,
            mask,
            faded,
            self.analysis.haze,
            lambda done, total: self.say(f"Repairing, part {done} of {total}"),
        )
        repair = first.then(repair) if first else repair
        trimmed = left_out & (
            marks.mask(approved) | marks.faded(approved) | marks.worn_paint(approved)
        )
        sound &= ~by_hand
        self.repaired = Decision(
            level, marks, frozenset(approved), by_hand, repair, trimmed, sound=sound
        )
        self.say("Looking for lost parts of faces")
        self.face = missing_face(self.repaired)
        self.saved = False
        if answers and not is_test_painting(self.original.fingerprint):
            try:
                self.keep_answers(answers)
            except OSError:  # a full disk must not cost anyone their repair
                traceback.print_exc()

    def full_size(self, shown: np.ndarray | None) -> np.ndarray:
        """A mask drawn on screen, at the size of the photo."""
        height, width = self.photo.shape[:2]
        if shown is None:
            return np.zeros((height, width), bool)
        size = (width, height)
        return cv2.resize(shown.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0

    def missing_face(self) -> list[int]:
        """What is lost of a face, as runs at the size used on screen."""
        if self.face is None:
            return []
        size = shown_size(self.photo)
        shown = cv2.resize(self.face.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
        # A little wider, so that the edge of the loss isn't missed at full size.
        brush = np.ones((SOFT_EDGE, SOFT_EDGE), np.uint8)
        return to_runs(cv2.dilate(shown, brush) > 0)

    def open_versions(self, data: bytes) -> None:
        self.say("Fitting the versions into the painting")
        self.versions = open_versions(
            data,
            self.original.fingerprint,
            self.photo,
            self.analysis,
            self.repaired,
            lambda n, total: self.say(f"Fitting in version {n} of {total}"),
        )

    def say(self, text: str) -> None:
        self.status = text


def read_photo(data: bytes) -> np.ndarray:
    try:
        photo = Image.open(io.BytesIO(data))
    except UnidentifiedImageError:
        raise ValueError("this file isn't a photo the app can read") from None
    if photo.width * photo.height > BIGGEST_PHOTO:
        raise ValueError("this photo has too many pixels to open. Save a smaller copy first")
    profile = photo.info.get("icc_profile")
    photo = ImageOps.exif_transpose(photo)
    if photo.mode[0] in "IF":
        photo = Image.fromarray(eight_bits(photo))
    photo = photo.convert("RGB")
    if profile:
        try:
            source = ImageCms.ImageCmsProfile(io.BytesIO(profile))
            photo = ImageCms.profileToProfile(photo, source, ImageCms.createProfile("sRGB"))
        except ImageCms.PyCMSError:
            pass  # a broken or non-RGB profile: use the colours as they are
    smallest = min(photo.size)
    photo.thumbnail((LONGEST_SIDE, LONGEST_SIDE), Image.Resampling.LANCZOS)
    if min(photo.size) < 100:
        problem = "too small" if smallest < 100 else "too long and narrow"
        raise ValueError(f"this photo is {problem} to work with")
    return np.asarray(photo)


def eight_bits(photo: Image.Image) -> np.ndarray:
    """A grey scan with finer steps than 8 bits. Pillow would cut off everything above 255."""
    values = np.nan_to_num(np.asarray(photo, np.float32))
    white = 65535
    if not photo.mode.startswith("I;16"):
        # These don't say what white is, so take the first usual value that nothing goes over.
        usual = (1, 255, 65535) if photo.mode == "F" else (255, 65535)
        white = next((n for n in usual if values.max() <= n), values.max())
    return (values / white * 255).clip(0, 255).round().astype(np.uint8)


def to_runs(mask: np.ndarray) -> list[int]:
    """A mask as [start, length, start, length, ...], reading along the rows."""
    edges = np.flatnonzero(np.diff(np.pad(mask.ravel().astype(np.int8), 1)))
    starts, ends = edges[::2], edges[1::2]
    return np.column_stack([starts, ends - starts]).ravel().tolist()


def varnish_curves(analysis: Analysis, strength: float) -> list[list[int]]:
    """What each brightness of red, green and blue turns into at this varnish strength."""
    greys = np.repeat(np.arange(256, dtype=np.uint8)[None, :, None], 3, axis=2)
    return remove_varnish(greys, analysis.varnish, strength)[0].T.tolist()


class Handler(BaseHTTPRequestHandler):
    session: Session

    def do_GET(self) -> None:
        if not self._is_local():
            return
        url, s = urlparse(self.path), self.session
        level = parse_qs(url.query).get("level", [LEVELS[0]])[0]
        if url.path == "/":
            self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
        elif url.path == "/status":
            self._send_json({"busy": s.busy, "status": s.status, "error": s.error})
        elif not self._is_open(url.query):
            return
        elif s.photo is not None and url.path == "/before":
            self._send(for_screen(s.photo), "image/jpeg")
        elif s.photo is not None and url.path == "/close":
            self._close(parse_qs(url.query))
        elif url.path in ("/after", "/changes", "/shares", "/change-map"):
            self._changes(url.path)
        elif s.photo is not None and url.path == "/missing-face":
            self._send_json({"runs": s.missing_face()})
        elif s.versions is not None and url.path == "/versions":
            v = s.versions
            self._send_json({"count": len(v.pictures), "picked": v.picked, "look": v.job.look})
        elif s.versions is not None and url.path == "/version":
            n = parse_qs(url.query).get("n", [""])[0]
            if n.isdecimal() and int(n) <= len(s.versions.pictures):
                self._send(for_screen(s.versions.close_up(int(n))), "image/jpeg")
            else:
                self.send_error(HTTPStatus.BAD_REQUEST, "There is no such version")
        elif s.analysis is None:
            self.send_error(HTTPStatus.NOT_FOUND)
        elif url.path == "/learned":
            test = is_test_painting(s.original.fingerprint)
            self._send_json({"paintings": len(saved_files()), "saved": s.saved, "test": test})
        elif level not in LEVELS:
            self.send_error(HTTPStatus.BAD_REQUEST, "There is no such level")
        elif url.path == "/marks":
            found = s.analysis.levels[level]
            self._send_json(
                {
                    "size": shown_size(s.photo),
                    "full_size": s.photo.shape[1::-1],
                    "held_back": level == "thorough" and s.analysis.held_back,
                    "marks": [
                        {
                            "id": m.id,
                            "kind": m.kind,
                            "confidence": round(m.confidence, 3),
                            "note": m.note,
                            "ask": m.ask,
                        }
                        for m in found.marks
                    ],
                    "groups": [
                        {"kind": g.kind, "place": g.place, "marks": g.marks}
                        for g in group_marks(found, s.analysis.areas)
                    ],
                    "varnish": round(s.analysis.varnish.depth, 3),
                }
            )
        elif url.path == "/map":
            marks = s.analysis.levels[level]
            self._send(map_for_screen(marks.map, marks.background()), "image/png")
        elif url.path in ("/curves", "/download", "/report"):
            strength = self._strength(url.query)
            if strength is None:
                self.send_error(HTTPStatus.BAD_REQUEST, "Strength must be from 0 to 1")
            elif url.path == "/curves":
                self._send_json(varnish_curves(s.analysis, strength))
            elif url.path == "/report":
                page = report(s.photo, s.original, s.result, s.analysis.varnish, strength)
                self._send(
                    page.encode(), "text/html; charset=utf-8", download="restoration-report.html"
                )
            else:
                decision = s.result
                result = s.photo if decision is None else decision.repair.picture
                picture = encode(remove_varnish(result, s.analysis.varnish, strength), ".png")
                self._send(picture, "image/png", download="restored.png")
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def _close(self, query: dict[str, list[str]]) -> None:
        """Part of the photo with all its detail. The box is measured at the size used on screen."""
        photo = self.session.photo
        width, height = shown_size(photo)
        try:
            left, top, wide, tall = (int(query[name][0]) for name in ("x", "y", "w", "h"))
        except (KeyError, ValueError):
            left = top = wide = tall = -1
        if not (0 <= left < left + wide <= width and 0 <= top < top + tall <= height):
            self.send_error(HTTPStatus.BAD_REQUEST, "That is not a part of the painting")
            return
        down, across = photo.shape[0] / height, photo.shape[1] / width
        rows = slice(round(top * down), round((top + tall) * down))
        cols = slice(round(left * across), round((left + wide) * across))
        self._send(for_screen(photo[rows, cols]), "image/jpeg")

    def _changes(self, path: str) -> None:
        photo, decision = self.session.photo, self.session.result
        if decision is None:
            self.send_error(HTTPStatus.NOT_FOUND)
        elif path == "/after":
            self._send(for_screen(decision.repair.picture), "image/jpeg")
        elif path == "/changes":
            certainty = decision.repair.certainty().astype(np.int32)
            self._send(map_for_screen(certainty), "image/png")
        elif path == "/shares":
            self._send_json(shares(decision.repair))
        else:
            picture = encode(change_map(photo, decision.repair), ".png")
            self._send(picture, "image/png", download="change-map.png")

    def do_POST(self) -> None:
        if not self._is_local():
            return
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 < length <= BIGGEST_UPLOAD:
            self.send_error(HTTPStatus.BAD_REQUEST, "That file is empty or too big")
            return
        body, s, url = self.rfile.read(length), self.session, urlparse(self.path)
        answer = {}
        if url.path == "/photo":
            answer = {"painting": secrets.token_hex(8)}
            name = unquote(self.headers.get("X-File-Name", ""))
            started = s.start(s.open_photo, body, name, answer["painting"])
        elif not self._is_open(url.query):
            return
        elif url.path == "/outline" and s.photo is not None:
            self._outline(body)
            return
        elif url.path == "/suggest" and s.analysis is not None:
            self._suggest(body)
            return
        elif url.path == "/forget" and s.analysis is not None:
            if s.busy:
                self.send_error(HTTPStatus.CONFLICT, "Still working on the last step")
                return
            forget_reviews()
            s.saved = False
            s.taste, s.reviewed, s.kinds = s.learned(s.original)
            self._send_json({})
            return
        elif url.path == "/notebook" and s.analysis is not None:
            self._notebook(body)
            return
        elif url.path == "/versions" and s.analysis is not None:
            started = s.start(s.open_versions, body)
        elif url.path == "/pick" and s.versions is not None:
            self._pick(body)
            return
        elif url.path == "/repair" and s.analysis is not None:
            try:
                wanted = json.loads(body)
                level = wanted["level"]
                if level not in LEVELS:
                    raise ValueError("unknown level")
                approved = {int(i) for i in wanted["approved"]}
                painted = {int(i) for i in wanted.get("painted", [])}
                added = self._added(wanted.get("added", []), wanted.get("areas", []))
                removed = self._added(wanted.get("removed", []), [])
                refused = self._added(wanted.get("refused", []), [])
                answers = None
                if wanted.get("learn", False):
                    answers = Answers(
                        {int(i) for i in wanted.get("rejected", [])} - approved,
                        {int(i) for i in wanted.get("clicked", [])},
                        self._added(wanted.get("unsure", []), []),
                    )
                amount = float(wanted.get("amount", 1))
                if not 0 <= amount <= 2:
                    raise ValueError("the amount must be from 0 to 2")
            except (ValueError, KeyError, TypeError):
                self.send_error(HTTPStatus.BAD_REQUEST, "Could not read what you approved")
                return
            drawn = added, amount, removed, answers, painted, refused
            started = s.start(s.repair, level, approved, *drawn)
        else:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        if started:
            self._send_json(answer)
        else:
            self.send_error(HTTPStatus.CONFLICT, "Still working on the last step")

    def _suggest(self, body: bytes) -> None:
        try:
            wanted = json.loads(body)
            level = wanted["level"]
            if level not in LEVELS:
                raise ValueError("unknown level")
            approved = {int(i) for i in wanted["approved"]}
            rejected = {int(i) for i in wanted["rejected"]} - approved
        except (ValueError, KeyError, TypeError):
            self.send_error(HTTPStatus.BAD_REQUEST, "Could not read your answers")
            return
        self._send_json(self.session.suggest(level, approved, rejected))

    def _outline(self, body: bytes) -> None:
        s = self.session
        width, height = shown_size(s.photo)
        try:
            clicks = [(float(x), float(y), bool(keep)) for x, y, keep in json.loads(body)["clicks"]]
            if not all(0 <= x < width and 0 <= y < height for x, y, _ in clicks):
                raise ValueError("a click is outside the painting")
        except (ValueError, KeyError, TypeError):
            self.send_error(HTTPStatus.BAD_REQUEST, "Could not read where you clicked")
            return
        if s.busy:
            self.send_error(HTTPStatus.CONFLICT, "Still working on the last step")
            return
        try:
            found = s.outline(clicks)
        except Exception:  # noqa: BLE001 - the rest of the app still works without outlining
            traceback.print_exc()
            self.send_error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "Outlining is not available. It needs the internet the first time",
            )
            return
        if found is None:
            self.send_error(HTTPStatus.CONFLICT, "Another photo was opened")
        else:
            self._send_json(found)

    def _notebook(self, body: bytes) -> None:
        s = self.session
        if s.busy:
            self.send_error(HTTPStatus.CONFLICT, "Still working on the last step")
            return
        try:
            wanted = json.loads(body)
            marked = [s.full_size(self._added(wanted[n], [])) for n in ("hair", "hairline")]
            count, look = int(wanted["count"]), str(wanted["look"])
            kind = PART_KIND if wanted.get("kind") == PART_KIND else HAIR_KIND
            page = ask_for_versions(
                s.original.fingerprint, s.photo, s.analysis, s.repaired, *marked, look, count, kind
            )
        except (KeyError, TypeError):
            self.send_error(HTTPStatus.BAD_REQUEST, "Could not read what you marked")
        except ValueError as error:
            self.send_error(HTTPStatus.BAD_REQUEST, str(error))
        except Exception:  # noqa: BLE001 - say that it failed instead of closing the connection
            traceback.print_exc()
            self.send_error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "Could not make the notebook. It needs the internet the first time",
            )
        else:
            self._send(page, "application/x-ipynb+json", download="rebuild-lost-part.ipynb")

    def _pick(self, body: bytes) -> None:
        versions = self.session.versions
        try:
            n = json.loads(body)["version"]
            if type(n) is not int or not 0 <= n <= len(versions.pictures):
                raise ValueError("no such version")
        except (ValueError, KeyError, TypeError):
            self.send_error(HTTPStatus.BAD_REQUEST, "There is no such version")
            return
        self.session.versions = versions.pick(n)
        self._send_json({})

    def _added(self, runs: list[int], areas: list[dict]) -> np.ndarray | None:
        """Damage a person painted on or outlined, at the size used on screen.

        `runs` is [start, length, start, length, ...]. Each of `areas` has its own runs, and
        says how to repair it. "fill" is the only way so far, and works like painted-on damage.
        """
        width, height = shown_size(self.session.photo)
        flat = np.zeros(width * height, bool)
        for area in areas:
            if area["repair"] != "fill":
                raise ValueError("unknown repair")
        for some in (runs, *(area["runs"] for area in areas)):
            for start, length in zip(some[::2], some[1::2], strict=True):
                if not (0 <= start and 0 < length and start + length <= flat.size):
                    raise ValueError("damage outside the painting")
                flat[int(start) : int(start) + int(length)] = True
        return flat.reshape(height, width) if flat.any() else None

    def _strength(self, query: str) -> float | None:
        try:
            strength = float(parse_qs(query).get("strength", ["0"])[0])
        except ValueError:
            return None
        return strength if 0 <= strength <= 1 else None

    def _is_open(self, query: str) -> bool:
        """Refuse requests about another painting than the open one, such as from an older tab."""
        if parse_qs(query).get("painting", [""])[0] == self.session.painting:
            return True
        self.send_error(HTTPStatus.CONFLICT, "Another photo was opened. Open this one again")
        return False

    def _is_local(self) -> bool:
        """Refuse requests that another website makes through your browser."""
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        if self.headers.get("Host") in hosts and (
            origin is None or origin in {f"http://{h}" for h in hosts}
        ):
            return True
        self.send_error(HTTPStatus.FORBIDDEN)
        return False

    def _send_json(self, value) -> None:
        self._send(json.dumps(value).encode(), "application/json")

    def _send(self, body: bytes, content_type: str, download: str | None = None) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{download}"')
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass


def make_server(port: int) -> ThreadingHTTPServer:
    handler = type("SessionHandler", (Handler,), {"session": Session()})
    return ThreadingHTTPServer(("127.0.0.1", port), handler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Restore a photo of a painting in your browser")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="don't open the page for me")
    args = parser.parse_args()
    server = make_server(args.port)
    address = f"http://127.0.0.1:{args.port}"
    print(f"Restoration app: {address}   (press Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()

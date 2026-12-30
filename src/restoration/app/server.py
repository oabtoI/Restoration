"""The before-and-after app: open a photo, approve the damage, and see it repaired.

    python -m restoration.app.server

Runs only on your own computer. Photos stay in memory and are never uploaded anywhere.
"""

import argparse
import io
import json
import threading
import traceback
import webbrowser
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
from restoration.app.report import Decision, Original, change_map, report, shares
from restoration.approvals.learn import Taste, load_taste
from restoration.approvals.reviews import (
    NO,
    NO_ANSWER,
    YES,
    Review,
    forget_reviews,
    is_test_painting,
    learn_from,
    read_reviews,
    save_review,
    spread_out,
)
from restoration.repair.restore import restore
from restoration.repair.rubbed import repair_worn
from restoration.select.outline import Outliner, load_sam
from restoration.varnish.colour import remove_varnish

PAGE = Path(__file__).with_name("page.html")
LONGEST_SIDE = 4000  # bigger photos are shrunk to this, to keep the wait reasonable
BIGGEST_UPLOAD = 200_000_000
SUGGEST = 0.3  # suggest approving a mark that is at least this likely to be damage
PRACTISED = {"missing_paint", "thin_lines"}  # the kinds that `approvals.practise` learned from
SOFT_EDGE = 3  # an outline grows by this many pixels on screen, to cover the soft edge of damage


class Session:
    """The one photo being worked on. Slow steps run in the background, one at a time."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.outlining = threading.Lock()  # one click at a time
        self.clear()

    def clear(self) -> None:
        self.outliner: Outliner | None = None
        self.photo: np.ndarray | None = None
        self.analysis: Analysis | None = None
        self.original: Original | None = None
        self.repaired: Decision | None = None  # the last repair, and what was approved for it
        self.taste: Taste | None = None  # learned from every review but the one of this photo
        self.reviewed = 0  # how many paintings it learned from
        self.kinds: set[str] = set()  # the kinds of mark answered in those
        self.saved = False  # whether the answers for this photo were kept to learn from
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

    def open_photo(self, data: bytes, name: str) -> None:
        self.status = "Opening the photo"
        photo = read_photo(data)  # if this fails, the painting already open stays open
        original = Original.of(data, name)
        self.analysis = self.repaired = None
        self.photo, self.original = photo, original
        analysis = analyse(self.photo, say=self.say)
        self.remember()
        self.analysis = analysis

    def remember(self) -> None:
        """Learn from the saved reviews. This photo's own is left out: its answers come live."""
        reviews = [r for r in read_reviews() if r.fingerprint != self.original.fingerprint]
        self.taste = learn_from(load_taste(WEIGHTS_DIR / "approvals.npz"), reviews)
        self.reviewed = len(reviews)
        self.kinds = {str(k) for r in reviews for k in np.unique(r.kinds[r.answers != NO_ANSWER])}

    def keep_answers(self, rejected: set[int], clicked: set[int]) -> None:
        """Save what was approved and rejected for the last repair, to learn from."""
        done, analysis = self.repaired, self.analysis
        marks = describable(done.marks)
        answers = [
            YES if m.id in done.approved else NO if m.id in rejected else NO_ANSWER for m in marks
        ]
        if (
            done.level not in analysis.described
            or set(answers) <= {NO_ANSWER}
            and not done.by_hand.any()
        ):
            return
        ids = np.array([m.id for m in marks], int)
        review = Review(
            fingerprint=self.original.fingerprint,
            name=self.original.name,
            level=done.level,
            features=analysis.described[done.level],
            kinds=np.array([m.kind for m in marks], dtype=str),
            answers=np.array(answers, int),
            clicked=np.isin(ids, list(clicked)),
            ids=ids,
            where=np.where(np.isin(done.marks.map, ids), done.marks.map, 0),
            final=done.marks.mask(done.approved) | done.by_hand,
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
        rejected: frozenset[int] = frozenset(),
        clicked: frozenset[int] = frozenset(),
        learn: bool = False,
    ) -> None:
        self.say("Repairing")
        marks = self.analysis.levels[level]
        mask, faded = marks.mask(approved), marks.faded(approved)
        by_hand = np.zeros(mask.shape, bool)
        if added is not None:
            size = mask.shape[::-1]
            by_hand = cv2.resize(added.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
            mask |= by_hand
        photo, worn, wear = self.photo, marks.worn_paint(approved), self.analysis.wear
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
        self.repaired = Decision(level, marks, frozenset(approved), by_hand, repair)
        self.saved = False
        if learn and not is_test_painting(self.original.fingerprint):
            try:
                self.keep_answers(set(rejected), set(clicked))
            except OSError:  # a full disk must not cost anyone their repair
                traceback.print_exc()

    def say(self, text: str) -> None:
        self.status = text


def read_photo(data: bytes) -> np.ndarray:
    try:
        photo = Image.open(io.BytesIO(data))
    except UnidentifiedImageError:
        raise ValueError("this file isn't a photo the app can read") from None
    profile = photo.info.get("icc_profile")
    photo = ImageOps.exif_transpose(photo).convert("RGB")
    if profile:
        try:
            source = ImageCms.ImageCmsProfile(io.BytesIO(profile))
            photo = ImageCms.profileToProfile(photo, source, ImageCms.createProfile("sRGB"))
        except ImageCms.PyCMSError:
            pass  # a broken or non-RGB profile: use the colours as they are
    photo.thumbnail((LONGEST_SIDE, LONGEST_SIDE), Image.Resampling.LANCZOS)
    if min(photo.size) < 100:
        raise ValueError("this photo is too small to work with")
    return np.asarray(photo)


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
        elif s.photo is not None and url.path == "/before":
            self._send(for_screen(s.photo), "image/jpeg")
        elif s.repaired is not None and url.path == "/after":
            self._send(for_screen(s.repaired.repair.picture), "image/jpeg")
        elif s.repaired is not None and url.path == "/changes":
            self._send(map_for_screen(s.repaired.repair.certainty().astype(np.int32)), "image/png")
        elif s.repaired is not None and url.path == "/shares":
            self._send_json(shares(s.repaired.repair))
        elif s.repaired is not None and url.path == "/change-map":
            picture = encode(change_map(s.photo, s.repaired.repair), ".png")
            self._send(picture, "image/png", download="change-map.png")
        elif s.analysis is None:
            self.send_error(HTTPStatus.NOT_FOUND)
        elif url.path == "/learned":
            test = is_test_painting(s.original.fingerprint)
            self._send_json({"paintings": len(read_reviews()), "saved": s.saved, "test": test})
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
                page = report(s.photo, s.original, s.repaired, s.analysis.varnish, strength)
                self._send(
                    page.encode(), "text/html; charset=utf-8", download="restoration-report.html"
                )
            else:
                result = s.photo if s.repaired is None else s.repaired.repair.picture
                picture = encode(remove_varnish(result, s.analysis.varnish, strength), ".png")
                self._send(picture, "image/png", download="restored.png")
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if not self._is_local():
            return
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 < length <= BIGGEST_UPLOAD:
            self.send_error(HTTPStatus.BAD_REQUEST, "That file is empty or too big")
            return
        body, s = self.rfile.read(length), self.session
        if self.path == "/photo":
            started = s.start(s.open_photo, body, unquote(self.headers.get("X-File-Name", "")))
        elif self.path == "/outline" and s.photo is not None:
            self._outline(body)
            return
        elif self.path == "/suggest" and s.analysis is not None:
            self._suggest(body)
            return
        elif self.path == "/forget" and s.analysis is not None:
            if s.busy:
                self.send_error(HTTPStatus.CONFLICT, "Still working on the last step")
                return
            forget_reviews()
            s.saved = False
            s.remember()
            self._send_json({})
            return
        elif self.path == "/repair" and s.analysis is not None:
            try:
                wanted = json.loads(body)
                level = wanted["level"]
                if level not in LEVELS:
                    raise ValueError("unknown level")
                approved = {int(i) for i in wanted["approved"]}
                rejected = {int(i) for i in wanted.get("rejected", [])} - approved
                clicked = {int(i) for i in wanted.get("clicked", [])}
                learn = bool(wanted.get("learn", False))
                added = self._added(wanted.get("added", []), wanted.get("areas", []))
                amount = float(wanted.get("amount", 1))
                if not 0 <= amount <= 2:
                    raise ValueError("the amount must be from 0 to 2")
            except (ValueError, KeyError, TypeError):
                self.send_error(HTTPStatus.BAD_REQUEST, "Could not read what you approved")
                return
            started = s.start(s.repair, level, approved, added, amount, rejected, clicked, learn)
        else:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        if started:
            self._send_json({})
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

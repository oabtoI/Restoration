"""The before-and-after app: open a photo, approve the damage, and see it repaired.

    python -m restoration.app.server

Runs only on your own computer. Photos stay in memory and the app never uploads them. To rebuild
lost hair, it can save part of a photo in a notebook, for you to run on Kaggle yourself.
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

from restoration.app.analyse import LEVELS, Analysis, analyse
from restoration.app.groups import group_marks
from restoration.app.pictures import encode, for_screen, map_for_screen, shown_size
from restoration.app.rebuild import Versions, add_hair, ask_for_versions, open_versions
from restoration.app.report import Decision, Original, change_map, report, shares
from restoration.repair.restore import restore
from restoration.repair.rubbed import repair_worn
from restoration.select.outline import Outliner, load_sam
from restoration.varnish.colour import remove_varnish

PAGE = Path(__file__).with_name("page.html")
LONGEST_SIDE = 4000  # bigger photos are shrunk to this, to keep the wait reasonable
BIGGEST_UPLOAD = 200_000_000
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
        self.versions: Versions | None = None  # of lost hair, to pick from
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

    def open_photo(self, data: bytes, name: str) -> None:
        self.status = "Opening the photo"
        photo = read_photo(data)  # if this fails, the painting already open stays open
        original = Original.of(data, name)
        self.analysis = self.repaired = self.versions = None
        self.photo, self.original = photo, original
        self.analysis = analyse(self.photo, say=self.say)

    def repair(
        self,
        level: str,
        approved: set[int],
        added: np.ndarray | None,
        amount: float = 1.0,
        removed: np.ndarray | None = None,
    ) -> None:
        """`added` and `removed` are what a person drew, at the size used on screen."""
        self.say("Repairing")
        marks = self.analysis.levels[level]
        mask, faded = marks.mask(approved), marks.faded(approved)
        by_hand, left_out = self.full_size(added), self.full_size(removed)
        mask = mask & ~left_out | by_hand
        faded &= ~left_out
        worn = marks.worn_paint(approved) & ~left_out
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
        self.repaired = Decision(level, marks, frozenset(approved), by_hand, repair, trimmed)

    def full_size(self, shown: np.ndarray | None) -> np.ndarray:
        """A mask drawn on screen, at the size of the photo."""
        height, width = self.photo.shape[:2]
        if shown is None:
            return np.zeros((height, width), bool)
        size = (width, height)
        return cv2.resize(shown.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0

    def open_versions(self, data: bytes) -> None:
        self.say("Fitting the versions into the painting")
        original = self.original.fingerprint
        self.versions = open_versions(data, original, self.photo, self.analysis, self.repaired)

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
        elif s.photo is not None and url.path == "/close":
            self._close(parse_qs(url.query))
        elif url.path in ("/after", "/changes", "/shares", "/change-map"):
            self._changes(url.path)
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
        body, s = self.rfile.read(length), self.session
        if self.path == "/photo":
            started = s.start(s.open_photo, body, unquote(self.headers.get("X-File-Name", "")))
        elif self.path == "/outline" and s.photo is not None:
            self._outline(body)
            return
        elif self.path == "/notebook" and s.analysis is not None:
            self._notebook(body)
            return
        elif self.path == "/versions" and s.analysis is not None:
            started = s.start(s.open_versions, body)
        elif self.path == "/pick" and s.versions is not None:
            self._pick(body)
            return
        elif self.path == "/repair" and s.analysis is not None:
            try:
                wanted = json.loads(body)
                level = wanted["level"]
                if level not in LEVELS:
                    raise ValueError("unknown level")
                approved = {int(i) for i in wanted["approved"]}
                added = self._added(wanted.get("added", []), wanted.get("areas", []))
                removed = self._added(wanted.get("removed", []), [])
                amount = float(wanted.get("amount", 1))
                if not 0 <= amount <= 2:
                    raise ValueError("the amount must be from 0 to 2")
            except (ValueError, KeyError, TypeError):
                self.send_error(HTTPStatus.BAD_REQUEST, "Could not read what you approved")
                return
            started = s.start(s.repair, level, approved, added, amount, removed)
        else:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        if started:
            self._send_json({})
        else:
            self.send_error(HTTPStatus.CONFLICT, "Still working on the last step")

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
            page = ask_for_versions(
                s.original.fingerprint, s.photo, s.analysis, s.repaired, *marked, look, count
            )
        except (KeyError, TypeError):
            self.send_error(HTTPStatus.BAD_REQUEST, "Could not read what you marked")
        except ValueError as error:
            self.send_error(HTTPStatus.BAD_REQUEST, str(error))
        else:
            self._send(page, "application/x-ipynb+json", download="rebuild-hair.ipynb")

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

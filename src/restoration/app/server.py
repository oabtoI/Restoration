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
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageOps, UnidentifiedImageError

from restoration.app.analyse import LEVELS, Analysis, analyse
from restoration.app.groups import group_marks
from restoration.repair.restore import restore
from restoration.select.outline import Outliner, load_sam
from restoration.varnish.colour import remove_varnish

PAGE = Path(__file__).with_name("page.html")
LONGEST_SIDE = 4000  # bigger photos are shrunk to this, to keep the wait reasonable
SHOWN_SIDE = 1600  # the size used on screen. Downloads use the full size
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
        self.repaired: np.ndarray | None = None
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

    def open_photo(self, data: bytes) -> None:
        self.status = "Opening the photo"
        photo = read_photo(data)  # if this fails, the painting already open stays open
        self.photo, self.analysis, self.repaired = photo, None, None
        self.analysis = analyse(self.photo, say=self.say)

    def repair(self, level: str, approved: set[int], added: np.ndarray | None) -> None:
        self.say("Repairing")
        marks = self.analysis.levels[level]
        mask, faded = marks.mask(approved), marks.faded(approved)
        if added is not None:
            size = mask.shape[::-1]
            mask |= cv2.resize(added.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
        self.repaired = restore(
            self.photo,
            mask,
            faded,
            self.analysis.haze,
            lambda done, total: self.say(f"Repairing, part {done} of {total}"),
        )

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


def shown_size(image: np.ndarray) -> tuple[int, int]:
    height, width = image.shape[:2]
    scale = min(1.0, SHOWN_SIDE / max(height, width))
    return round(width * scale), round(height * scale)


def to_runs(mask: np.ndarray) -> list[int]:
    """A mask as [start, length, start, length, ...], reading along the rows."""
    edges = np.flatnonzero(np.diff(np.pad(mask.ravel().astype(np.int8), 1)))
    starts, ends = edges[::2], edges[1::2]
    return np.column_stack([starts, ends - starts]).ravel().tolist()


def for_screen(image: np.ndarray) -> bytes:
    return encode(cv2.resize(image, shown_size(image), interpolation=cv2.INTER_AREA), ".jpg")


def map_for_screen(where: np.ndarray, patches: np.ndarray | None = None) -> bytes:
    """The numbered marks as a picture: the number is red + 256 * green + 65536 * blue."""
    width, height = shown_size(where)
    # Take the largest number in each block, so that thin cracks and specks don't disappear.
    tall, wide = where.shape
    faded = np.zeros(where.shape, bool) if patches is None else (where == patches) & (where > 0)
    blocks = np.zeros((height, width), np.int32)
    # Faded patches go first, so that a thin crack on top of one still shows.
    for layer in (np.where(faded, where, 0), np.where(faded, 0, where)):
        found = np.zeros_like(blocks)
        rows, cols = np.nonzero(layer)
        np.maximum.at(found, (rows * height // tall, cols * width // wide), layer[rows, cols])
        blocks = np.where(found > 0, found, blocks)
    colours = np.stack([blocks & 255, blocks >> 8 & 255, blocks >> 16 & 255], axis=-1)
    return encode(colours.astype(np.uint8), ".png")


def encode(image: np.ndarray, kind: str) -> bytes:
    options = [cv2.IMWRITE_JPEG_QUALITY, 92] if kind == ".jpg" else []
    return cv2.imencode(kind, image[..., ::-1], options)[1].tobytes()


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
            self._send(for_screen(s.repaired), "image/jpeg")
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
                    "marks": [
                        {"id": m.id, "kind": m.kind, "confidence": round(m.confidence, 3)}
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
            self._send(map_for_screen(marks.map, marks.patches), "image/png")
        elif url.path in ("/curves", "/download"):
            strength = self._strength(url.query)
            if strength is None:
                self.send_error(HTTPStatus.BAD_REQUEST, "Strength must be from 0 to 1")
            elif url.path == "/curves":
                self._send_json(varnish_curves(s.analysis, strength))
            else:
                result = s.photo if s.repaired is None else s.repaired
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
            started = s.start(s.open_photo, body)
        elif self.path == "/outline" and s.photo is not None:
            self._outline(body)
            return
        elif self.path == "/repair" and s.analysis is not None:
            try:
                wanted = json.loads(body)
                level = wanted["level"]
                if level not in LEVELS:
                    raise ValueError("unknown level")
                approved = {int(i) for i in wanted["approved"]}
                added = self._added(wanted.get("added", []), wanted.get("areas", []))
            except (ValueError, KeyError, TypeError):
                self.send_error(HTTPStatus.BAD_REQUEST, "Could not read what you approved")
                return
            started = s.start(s.repair, level, approved, added)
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

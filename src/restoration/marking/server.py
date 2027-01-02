"""Mark specks, dirt and stains in your browser.

    python -m restoration.marking.server

Runs only on your own computer. Marks are saved in data/marks/ each time you move on.
"""

import argparse
import io
import json
import webbrowser
from http import HTTPStatus
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from restoration.marking.crops import load_crop, load_marks, load_whole, read_crops, save_marks

PAGE = Path(__file__).with_name("page.html")


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if not self._is_local():
            return
        if self.path == "/":
            self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/crops":
            crops = [
                {
                    "id": c.id,
                    "title": c.title,
                    "artist": c.artist,
                    "size": c.size,
                    "done": c.marks_path.exists(),
                }
                for c in read_crops()
            ]
            self._send(json.dumps(crops).encode(), "application/json")
        elif crop := self._crop("/image/"):
            self._send_picture(crop, load_crop, "PNG", compress_level=1)
        elif crop := self._crop("/whole/"):
            self._send_picture(crop, load_whole, "JPEG", quality=88)
        elif crop := self._crop("/marks/"):
            marks = load_marks(crop)
            if marks is None:
                marks = np.zeros((crop.size, crop.size), np.uint8)
            self._send(marks.tobytes(), "application/octet-stream")
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if not self._is_local():
            return
        crop = self._crop("/marks/")
        if crop is None:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        expected = crop.size * crop.size
        if self.headers.get("Content-Length") != str(expected):
            self.send_error(HTTPStatus.BAD_REQUEST, "Marks have the wrong size")
            return
        marks = np.frombuffer(self.rfile.read(expected), np.uint8)
        try:
            save_marks(crop, marks.reshape(crop.size, crop.size))
        except ValueError as error:
            self.send_error(HTTPStatus.BAD_REQUEST, str(error))
            return
        self._send(b"{}", "application/json")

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

    def _crop(self, prefix: str):
        if not self.path.startswith(prefix):
            return None
        return next((c for c in read_crops() if c.id == self.path[len(prefix) :]), None)

    def _send_picture(self, crop, load, file_type: str, **options) -> None:
        try:
            image = load(crop)
        except (OSError, HTTPException) as error:
            self.send_error(HTTPStatus.BAD_GATEWAY, f"Could not download the painting: {error}")
            return
        buffer = io.BytesIO()
        image.save(buffer, format=file_type, **options)
        self._send(buffer.getvalue(), f"image/{file_type.lower()}")

    def _send(self, body: bytes, content_type: str) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Mark specks, dirt and stains in your browser")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="don't open the page for me")
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    address = f"http://127.0.0.1:{args.port}"
    print(f"Marking page: {address}   (press Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. Your marks are in data/marks/")


if __name__ == "__main__":
    main()

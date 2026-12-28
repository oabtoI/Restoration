"""Answer "is this a speck?" for single spots, in your browser.

    python -m restoration.marking.specks

Runs only on your own computer. Each answer is saved in data/speck_answers.json right away.
"""

import argparse
import json
import webbrowser
from http import HTTPStatus
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Lock

from restoration.marking.crops import load_crop, load_whole
from restoration.marking.server import Handler
from restoration.marking.spots import read_answers, read_spots, save_answer

PAGE = Path(__file__).with_name("specks.html")
SAVING = Lock()  # one answer at a time, so two quick ones can't overwrite each other


class SpeckHandler(Handler):
    def do_GET(self) -> None:
        if not self._is_local():
            return
        if self.path == "/":
            self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/spots":
            spots, is_open = read_spots()
            answers = read_answers()
            listed = [
                {"id": s.id, "title": s.title, "artist": s.artist, "answer": answers.get(s.id)}
                for s in spots[:is_open]
            ]
            answer = {"total": len(spots), "spots": listed}
            self._send(json.dumps(answer).encode(), "application/json")
        elif spot := self._spot("/image/"):
            self._send_picture(spot, load_crop, "PNG", compress_level=1)
        elif spot := self._spot("/whole/"):
            self._send_picture(spot, load_whole, "JPEG", quality=88)
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if not self._is_local():
            return
        spot = self._spot("/answer/")
        if spot is None:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        length = self.headers.get("Content-Length", "")
        if not length.isdigit() or int(length) > 20:
            self.send_error(HTTPStatus.BAD_REQUEST, "The answer has the wrong size")
            return
        try:
            with SAVING:
                save_answer(spot, self.rfile.read(int(length)).decode())
        except ValueError as error:
            self.send_error(HTTPStatus.BAD_REQUEST, str(error))
            return
        self._send(b"{}", "application/json")

    def _spot(self, prefix: str):
        if not self.path.startswith(prefix):
            return None
        spots, is_open = read_spots()
        return next((s for s in spots[:is_open] if s.id == self.path[len(prefix) :]), None)


def main() -> None:
    parser = argparse.ArgumentParser(description='Answer "is this a speck?" for single spots')
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="don't open the page for me")
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), SpeckHandler)
    address = f"http://127.0.0.1:{args.port}"
    print(f"Speck page: {address}   (press Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. Your answers are in data/speck_answers.json")


if __name__ == "__main__":
    main()

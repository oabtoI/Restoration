"""Save files safely, and notice when files saved earlier no longer fit the code.

Slow steps keep what they made, so that they can carry on after a stop. That only works if a file
is never half written, and never used again after the thing it was made from has changed.
"""

import hashlib
import json
import os
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import BinaryIO


@contextmanager
def whole_file(path: Path) -> Iterator[BinaryIO]:
    """A file to write to, which only gets its name once all of it is written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # A name of its own, so that two programs saving the same file don't get in each other's way.
    unfinished = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.part")
    try:
        with unfinished.open("wb") as file:
            yield file
        os.replace(unfinished, path)
    finally:
        unfinished.unlink(missing_ok=True)


def check_made_from(saved: Path, *sources: object) -> None:
    """Stop if the file or folder `saved` was made from something else than `sources`.

    Modules and existing paths count by what is in them, and anything else by its value. What was
    saved before this check existed can't be judged, so that only gets a warning.
    """
    now = [_describe(source) for source in sources]
    note = saved.with_name(saved.name + ".made-from.json")
    exists = saved.is_file() or (saved.is_dir() and any(saved.iterdir()))
    if exists and note.exists():
        if json.loads(note.read_text()) != now:
            raise ValueError(
                f"{saved} was made by other code, weights or settings. Delete or move it, and run "
                "this again to make it anew"
            )
        return
    if exists:
        print(f"Using {saved}, but can't tell what it was made from", flush=True)
        return
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text(json.dumps(now, indent=1) + "\n")


def _describe(source: object) -> list[str]:
    if isinstance(source, ModuleType):
        name, path = source.__name__, Path(source.__file__)
    elif isinstance(source, Path) and source.is_file():
        name, path = source.name, source
    else:
        return [repr(source)]
    return [name, hashlib.sha256(path.read_bytes()).hexdigest()]

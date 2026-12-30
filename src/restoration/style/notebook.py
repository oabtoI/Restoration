"""Write a Kaggle notebook that paints one job. The pictures are stored inside it."""

import base64
import json

BIGGEST = 1_000_000  # bytes. Kaggle doesn't import a larger notebook
PLACE = "/kaggle/temp/restoration"

START = """# Rebuild {what}

This notebook paints {count} versions of {what} you marked, so that you can pick one in the app.

**Everything it paints is a guess.** The original paint is gone, so this is a believable \
version, not the artist's.

**Before you run it**, open the panel on the right side of the page:
1. Under **Accelerator**, choose **GPU T4 x2**.
2. Turn **Internet** on.

Then click **Save Version**, choose **Save & Run All (Commit)**, and click **Save**. It takes \
about half an hour, and you can close the page while it runs. When it's done, open the version, go \
to **Output**, and download `hair-versions.zip`. Open that file in the app."""

CHECK = """import torch

assert torch.cuda.is_available(), "Choose GPU T4 x2 under Accelerator, then run again."
print("GPU ready:", torch.cuda.get_device_name(0))"""

INSTALL = f"""!rm -rf {PLACE}
!git clone --quiet --depth 1 --branch before-and-after https://github.com/oabtoI/Restoration {PLACE}
%cd {PLACE}
!pip install --quiet -e ".[style]"
import os

os.environ["PYTHONPATH"] = "{PLACE}/src"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1\""""

UNPACK = """import base64
from pathlib import Path

FILES = {files}
Path("job").mkdir(exist_ok=True)
for name, data in FILES.items():
    Path("job", name).write_bytes(base64.b64decode(data))"""

PAINT = "!python -m restoration.style.versions job /kaggle/working/hair-versions.zip"

LOOK = """import io
import zipfile

from PIL import Image

with zipfile.ZipFile("/kaggle/working/hair-versions.zip") as archive:
    kind = "hairline" if "hairline-1.png" in archive.namelist() else "version"
    names = sorted(name for name in archive.namelist() if name.startswith(kind + "-"))
    pictures = [Image.open(io.BytesIO(archive.read(name))).convert("RGB") for name in names]
width, height = (side // 2 for side in pictures[0].size)
sheet = Image.new("RGB", (width * len(pictures), height))
for n, picture in enumerate(pictures):
    sheet.paste(picture.resize((width, height)), (n * width, 0))
sheet"""


def notebook(files: dict[str, bytes], count: int, what: str = "the hair") -> bytes:
    """`files` are the files of a job."""
    inside = json.dumps({name: base64.b64encode(data).decode() for name, data in files.items()})
    cells = [
        _words(START.format(count=count, what=what)),
        _code(CHECK),
        _code(INSTALL),
        _words("**This part of your painting**, and what you marked on it."),
        _code(UNPACK.format(files=inside), hidden=True),
        _words("**Paint the versions.** This first downloads the painting model, about 16 GB."),
        _code(PAINT),
        _words("A quick look. The app fits each version into the painting more carefully."),
        _code(LOOK),
    ]
    kaggle = {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True}
    about = {
        "kaggle": kaggle | {"language": "python", "sourceType": "notebook"},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    book = {"cells": cells, "metadata": about, "nbformat": 4, "nbformat_minor": 4}
    data = json.dumps(book, indent=1).encode()
    if len(data) > BIGGEST:
        raise ValueError("the marked area is too detailed to fit in one notebook")
    return data


def _words(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def _code(text: str, hidden: bool = False) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {"_kg_hide-input": True} if hidden else {},
        "outputs": [],
        "source": text,
    }

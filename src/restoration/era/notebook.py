"""Write the Kaggle notebook for `restoration.era.guided`.

    python -m restoration.era.notebook era-test.ipynb

It gets the app from GitHub, then adds the files listed here, in case they are newer.
"""

import argparse
import base64
import json
from pathlib import Path

from restoration.style.notebook import CHECK, INSTALL, _code, _words

FILES = (
    "src/restoration/era/__init__.py",
    "src/restoration/era/dates.py",
    "src/restoration/era/guided.py",
    "src/restoration/era/looks.py",
    "src/restoration/style/painter.py",
    "splits/era_fills.json",
)
START = """# Does a painting from the same time help a repair?

This hides part of 20 undamaged Met paintings and fills each hole in five ways. We know the real \
paint, so we can measure which way comes closest. Everything here is free.

**Before you run it**, open the panel on the right side of the page:
1. Under **Accelerator**, choose **GPU T4 x2**.
2. Turn **Internet** on.

Then click **Save Version**, choose **Save & Run All (Commit)**, and click **Save**. You can close \
the page while it runs. When it's done, open the version, go to **Output**, and download \
`era-test.zip`."""
UNPACK = """import base64
from pathlib import Path

FILES = {files}
for name, data in FILES.items():
    Path(name).parent.mkdir(parents=True, exist_ok=True)
    Path(name).write_bytes(base64.b64decode(data))"""
TRY = """import subprocess
import sys

OUT = "/kaggle/working/era"
RUN = [sys.executable, "-m", "restoration.era.guided"]
subprocess.run([*RUN, "--paint", OUT, "--limit", "1"], check=True)
subprocess.run([*RUN, "--score", OUT], check=True)"""
PAINT = """gpus = torch.cuda.device_count()
jobs = []
for n in range(gpus):
    here = os.environ | {"CUDA_VISIBLE_DEVICES": str(n)}
    shard = ["--shard", str(n), "--shards", str(gpus), "--minutes", "400"]
    jobs.append(subprocess.Popen([*RUN, "--paint", OUT, *shard], env=here))
failed = [n for n, job in enumerate(jobs) if job.wait()]
print("GPUs that stopped early:", failed or "none")"""
SCORE = """import shutil

subprocess.run([*RUN, "--score", OUT], check=False)
shutil.make_archive("/kaggle/working/era-test", "zip", OUT)
shutil.rmtree(OUT)
print("Done. Download era-test.zip from the Output tab.")"""


def notebook(root: Path = Path(".")) -> bytes:
    inside = {name: base64.b64encode((root / name).read_bytes()).decode() for name in FILES}
    cells = [
        _words(START),
        _code(CHECK),
        _code(INSTALL),
        _code(UNPACK.format(files=json.dumps(inside)), hidden=True),
        _words("**A tiny run first:** one painting, start to finish. If this fails, all stops."),
        _code(TRY),
        _words("**The other paintings**, split over the two GPUs."),
        _code(PAINT),
        _words("**Scores.** For the first two numbers, lower is better. Texture is best near 1."),
        _code(SCORE),
    ]
    kaggle = {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True}
    about = {
        "kaggle": kaggle | {"language": "python", "sourceType": "notebook"},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    book = {"cells": cells, "metadata": about, "nbformat": 4, "nbformat_minor": 4}
    return json.dumps(book, indent=1).encode()


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the Kaggle notebook for the era test")
    parser.add_argument("path", type=Path)
    given = parser.parse_args()
    given.path.parent.mkdir(parents=True, exist_ok=True)
    given.path.write_bytes(notebook())
    print("Saved", given.path)


if __name__ == "__main__":
    main()

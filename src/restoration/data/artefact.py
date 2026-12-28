"""Index and load ARTeFACT, a dataset of damaged artworks with hand-drawn labels.

Build the index (about 4 GB of downloads, kept in the Hugging Face cache):

    python -m restoration.data.artefact
"""

import argparse
import csv
import io
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

from restoration.labels import CLASSES, CLEAN, damage_mask

REPO = "danielaivanova/damaged-media"
REVISION = "eabf09542f871c6c61147474408704152e08f831"  # pinned so results can be reproduced
INDEX_PATH = Path("data/artefact_index.csv")
THUMBNAIL_DIR = Path("data/thumbnails")
THUMBNAIL_SIZE = 640

# Some scans are larger than Pillow's safety limit. The files come from a pinned, known source.
Image.MAX_IMAGE_PIXELS = None


@dataclass(frozen=True)
class Record:
    """One artwork: where it is stored and what its labels contain."""

    id: str
    type: str
    material: str
    content: str
    width: int
    height: int
    shard: str
    row_group: int
    row: int
    damaged_share: float
    classes: tuple[int, ...]

    @property
    def is_painting(self) -> bool:
        return self.type == "Painting"


def decode_labels(data: bytes) -> np.ndarray:
    """Read a label image as class numbers (0 clean, 1-15 damage, 255 background).

    The files store 32-bit integers, so class numbers must be read directly, not through a
    colour conversion.
    """
    labels = np.asarray(Image.open(io.BytesIO(data)))
    if labels.ndim != 2:
        raise ValueError(f"expected a single-channel label image, got shape {labels.shape}")
    if not np.isin(np.unique(labels), [CLEAN, *CLASSES, 255]).all():
        raise ValueError("label image contains unknown class numbers")
    return labels.astype(np.uint8)


def load(record: Record) -> tuple[np.ndarray, np.ndarray]:
    """Return an artwork as an RGB image and its label map, both at full size."""
    path = hf_hub_download(REPO, record.shard, repo_type="dataset", revision=REVISION)
    table = pq.ParquetFile(path).read_row_group(record.row_group, columns=["image", "annotation"])
    image = Image.open(io.BytesIO(table["image"][record.row].as_py()["bytes"])).convert("RGB")
    labels = decode_labels(table["annotation"][record.row].as_py()["bytes"])
    if labels.shape != (image.height, image.width):
        raise ValueError(f"{record.id}: image and labels have different sizes")
    return np.asarray(image), labels


def read_index(path: Path = INDEX_PATH) -> list[Record]:
    with open(path, newline="") as file:
        return [
            Record(
                id=row["id"],
                type=row["type"],
                material=row["material"],
                content=row["content"],
                width=int(row["width"]),
                height=int(row["height"]),
                shard=row["shard"],
                row_group=int(row["row_group"]),
                row=int(row["row"]),
                damaged_share=float(row["damaged_share"]),
                classes=tuple(int(c) for c in row["classes"].split()),
            )
            for row in csv.DictReader(file)
        ]


def _index_shard(shard: str, thumbnail_dir: Path) -> list[dict]:
    path = hf_hub_download(REPO, shard, repo_type="dataset", revision=REVISION)
    parquet = pq.ParquetFile(path)
    rows = []
    for group in range(parquet.num_row_groups):
        table = parquet.read_row_group(
            group, columns=["id", "type", "material", "content", "image", "annotation"]
        )
        for i in range(table.num_rows):
            labels = decode_labels(table["annotation"][i].as_py()["bytes"])
            present = np.bincount(labels.ravel(), minlength=256)
            damaged = int(np.count_nonzero(damage_mask(labels)))
            artwork = damaged + int(present[CLEAN])
            record_id = table["id"][i].as_py()

            image = Image.open(io.BytesIO(table["image"][i].as_py()["bytes"]))
            if image.size != labels.shape[::-1]:
                raise ValueError(f"{record_id}: image and labels have different sizes")
            image.draft("RGB", (THUMBNAIL_SIZE, THUMBNAIL_SIZE))
            image = image.convert("RGB")
            image.thumbnail((THUMBNAIL_SIZE, THUMBNAIL_SIZE))
            image.save(thumbnail_dir / f"{record_id}.jpg", quality=90)

            rows.append(
                {
                    "id": record_id,
                    "type": table["type"][i].as_py(),
                    "material": table["material"][i].as_py(),
                    "content": table["content"][i].as_py(),
                    "width": labels.shape[1],
                    "height": labels.shape[0],
                    "shard": shard,
                    "row_group": group,
                    "row": i,
                    "damaged_share": round(damaged / artwork, 6) if artwork else 0.0,
                    "classes": " ".join(str(c) for c in CLASSES if present[c]),
                }
            )
    return rows


def build_index(
    path: Path = INDEX_PATH, thumbnail_dir: Path = THUMBNAIL_DIR, workers: int = 2
) -> int:
    """Read every artwork once, then save the index and small previews."""
    files = HfApi().list_repo_files(REPO, repo_type="dataset", revision=REVISION)
    shards = sorted(f for f in files if f.endswith(".parquet"))
    thumbnail_dir.mkdir(parents=True, exist_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    with ProcessPoolExecutor(workers) as pool:
        index_shard = partial(_index_shard, thumbnail_dir=thumbnail_dir)
        for done, shard_rows in enumerate(pool.map(index_shard, shards), start=1):
            rows += shard_rows
            print(f"{done}/{len(shards)} files read", flush=True)

    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the ARTeFACT index")
    parser.add_argument(
        "--workers", type=int, default=2, help="files read at once; each can need 3 GB of memory"
    )
    print(f"Indexed {build_index(workers=parser.parse_args().workers)} artworks")

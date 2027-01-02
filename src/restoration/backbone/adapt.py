"""Teach DINOv2 about paintings without any labels. Needs a GPU to be quick.

    python -m restoration.backbone.adapt

This is DIET-CP (https://arxiv.org/abs/2509.06990). Every painting gets its own number, and the
model learns to say which painting a small crop came from. Only DINOv2's last two blocks change.

The paper also blurs its crops. We don't, because blur would teach the model to ignore cracks.
"""

import argparse
import io
import json
import re
import ssl
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import certifi
import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from torch.nn import functional as F

from restoration.baselines.unusualness import MEAN, STD, load_model
from restoration.detector.healthy import LIST_PATH as HEALTHY_LIST
from restoration.device import DEVICE
from restoration.era.search import real_damage_ids
from restoration.marking.crops import IMAGE_URL, read_crops
from restoration.style.evaluate import LIST_PATH as HAIR_LIST
from restoration.varnish.paintings import CATALOGUE, read_groups

FOLDER = Path("outputs/backbone")
LONGEST_SIDE = 1400  # big enough for cracks to show in a crop
CROP = 224
PER_ARTIST = 4
TRAINED_BLOCKS = 2
BATCH, RATE, WEIGHT_DECAY, SMOOTHING = 32, 1e-4, 0.05, 0.3


def choose_paintings(count: int, seed: int = 0) -> list[int]:
    """Met paintings that aren't in any of our tests, nor by the artists in most of them.

    The model in docs/more-artworks.md was made before the last two lists were left out here. It
    has seen up to ten of those paintings, so it must not be tested on them.
    """
    crops, groups = read_crops(), read_groups()
    healthy = json.loads(HEALTHY_LIST.read_text())
    tested = {c.object_id for c in crops} | {n for g in ("choose", "test") for n in healthy[g]}
    rows = [row for g in ("choose", "test") for row in groups[g]]
    tested |= {row["object_id"] for row in rows} | real_damage_ids()
    portraits = json.loads(HAIR_LIST.read_text())
    tested |= {entry["object_id"] for group in portraits.values() for entry in group}
    tested_artists = {c.artist for c in crops} | {row["artist"] for row in rows}
    columns = ["object_id", "artist", "object_name", "medium"]
    table = pq.read_table(hf_hub_download(**CATALOGUE), columns=columns).to_pylist()
    chosen, by_artist = [], {}
    for n in np.random.default_rng(seed).permutation(len(table)):
        row = table[n]
        artist = row["artist"] or ""
        if (
            row["object_id"] in tested
            or artist in tested_artists
            or "Painting" not in (row["object_name"] or "")
            or not re.search(r"\b(oil|tempera)\b", (row["medium"] or "").lower())
            or by_artist.get(artist, 0) >= PER_ARTIST
        ):
            continue
        by_artist[artist] = by_artist.get(artist, 0) + 1
        chosen.append(row["object_id"])
    return chosen[:count]


def download(object_id: int) -> np.ndarray | None:
    """One painting at a medium size, or None if The Met's bucket doesn't have it."""
    path = FOLDER / "paintings" / f"{object_id}.jpg"
    if not path.exists():
        security = ssl.create_default_context()
        security.load_verify_locations(certifi.where())
        url = IMAGE_URL.format(object_id=object_id)
        try:
            with urllib.request.urlopen(url, timeout=60, context=security) as response:
                photo = Image.open(io.BytesIO(response.read()))
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            raise
        photo.draft("RGB", (LONGEST_SIDE, LONGEST_SIDE))
        photo = photo.convert("RGB")
        photo.thumbnail((LONGEST_SIDE, LONGEST_SIDE), Image.Resampling.LANCZOS)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".tmp")
        photo.save(partial, format="JPEG", quality=95)
        partial.replace(path)
    image = np.asarray(Image.open(path).convert("RGB"))
    return image if min(image.shape[:2]) >= CROP else None


class RandomCrops(torch.utils.data.Dataset):
    """A random crop of a painting, and the number of the painting."""

    def __init__(self, images: list[np.ndarray], length: int, seed: int) -> None:
        self.images, self.length, self.seed = images, length, seed

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, position: int) -> tuple[torch.Tensor, int]:
        rng = np.random.default_rng([self.seed, position])
        number = position % len(self.images)
        image = self.images[number]
        side = int(rng.integers(CROP // 2, min(3 * CROP, *image.shape[:2]) + 1))
        top, left = (int(rng.integers(0, n - side + 1)) for n in image.shape[:2])
        crop = image[top : top + side, left : left + side]
        how = cv2.INTER_AREA if side > CROP else cv2.INTER_CUBIC
        crop = cv2.resize(crop, (CROP, CROP), interpolation=how).astype(np.float32) / 255
        if rng.random() < 0.5:
            crop = crop[:, ::-1]
        if rng.random() < 0.3:  # brightness, contrast and tint, so colour alone isn't enough
            crop = (crop - 0.5) * rng.uniform(0.7, 1.3) + 0.5 + rng.uniform(-0.1, 0.1)
            crop = crop * rng.uniform(0.9, 1.1, 3).astype(np.float32)
        if rng.random() < 0.2:
            crop = np.repeat(crop.mean(axis=2, keepdims=True), 3, axis=2)
        crop = ((crop.clip(0, 1) - MEAN) / STD).astype(np.float32)
        return torch.from_numpy(np.ascontiguousarray(crop.transpose(2, 0, 1))), number


def adapt(images: list[np.ndarray], epochs: int, seed: int = 0, workers: int = 4):
    """Return DINOv2 after training, and the names of the weights that were trained."""
    torch.manual_seed(seed)
    model = load_model().to(DEVICE)
    model.requires_grad_(False)
    trained = [*model.encoder.layer[-TRAINED_BLOCKS:], model.layernorm]
    names = {id(p): n for n, p in model.named_parameters()}
    weights = [p for part in trained for p in part.parameters()]
    guess = torch.nn.Linear(model.config.hidden_size, len(images)).to(DEVICE)
    steps = epochs * len(images) // BATCH
    warm_up = steps // 20  # at first only the new layer learns, so its early mistakes do no harm
    groups = [{"params": weights}, {"params": guess.parameters()}]
    optimiser = torch.optim.AdamW(groups, RATE, weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, RATE, steps, pct_start=0.1)
    loader = torch.utils.data.DataLoader(
        RandomCrops(images, steps * BATCH, seed), BATCH, num_workers=workers, drop_last=True
    )
    scaler = torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda")  # 16-bit maths needs it
    started, recent, right = time.time(), [], []
    for step, (crops, numbers) in enumerate(loader, start=1):
        if step == warm_up + 1:
            for p in weights:
                p.requires_grad_(True)
        crops, numbers = crops.to(DEVICE), numbers.to(DEVICE)
        with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
            # The damage finder reads patches, so train on their average, not on the summary token.
            seen = model(pixel_values=crops).last_hidden_state[:, 1:].mean(dim=1)
            answers = guess(seen)
        loss = F.cross_entropy(answers.float(), numbers, label_smoothing=SMOOTHING)
        optimiser.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimiser)
        scaler.update()
        schedule.step()
        recent.append(loss.item())
        right.append((answers.argmax(1) == numbers).float().mean().item())
        if step % 200 == 0 or step == steps:
            print(
                f"  step {step}/{steps}  loss {np.mean(recent):.3f}  "
                f"right painting {np.mean(right):.0%}  {time.time() - started:.0f} s",
                flush=True,
            )
            recent, right = [], []
    return model.eval().cpu(), [names[id(p)] for p in weights]


def main() -> None:
    parser = argparse.ArgumentParser(description="Teach DINOv2 about paintings")
    parser.add_argument("--paintings", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    with ThreadPoolExecutor(16) as pool:
        images = [i for i in pool.map(download, choose_paintings(args.paintings)) if i is not None]
    print(f"{len(images)} paintings ready", flush=True)
    model, names = adapt(images, args.epochs, args.seed)
    state = model.state_dict()
    FOLDER.mkdir(parents=True, exist_ok=True)
    # Only the changed part, so the file is small enough to send around.
    torch.save({name: state[name].clone() for name in names}, FOLDER / "paintings.pt")
    print(f"Saved {FOLDER / 'paintings.pt'}")


if __name__ == "__main__":
    main()

"""A small separate model that finds specks at a painting's full size.

    python -m restoration.detector.specks

The main detector shrinks paintings, which leaves most specks one or two pixels wide, so it can't
learn them. This one never shrinks anything. It is trained only on specks we drew ourselves.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from restoration.data.artefact import load, read_index
from restoration.detector.fake_specks import add_specks
from restoration.detector.model import _block, _resize
from restoration.jpeg import as_jpeg
from restoration.labels import CLEAN
from restoration.saved import whole_file
from restoration.splits import SPLIT_PATH

TILES_DIR = Path("outputs/detector/tiles")
RUN_DIR = Path("outputs/detector/runs/speck_net")
TILE, TILES_PER_PAINTING = 512, 12
CROP, BATCH = 128, 16
HELD_OUT_FOLD = 0  # kept out of training, to check the model on drawn specks


class SpeckNet(nn.Module):
    """Looks at colour differences only, so a speck looks the same on dark and on light paint."""

    def __init__(self, width: int = 16) -> None:
        super().__init__()
        self.look_fine = _block(3, width)
        self.look_middle = _block(width, 2 * width)
        self.look_wide = _block(2 * width, 4 * width)
        self.build_middle = _block(6 * width, 2 * width)
        self.build_fine = _block(3 * width, width)
        self.head = nn.Conv2d(width, 1, kernel_size=1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        # The average colour nearby. Rows then columns gives the same answer much faster.
        nearby = image
        for size, padding in (((31, 1), (15, 0)), ((1, 31), (0, 15))):
            nearby = F.avg_pool2d(nearby, size, 1, padding, count_include_pad=False)
        fine = self.look_fine((image - nearby) * 4)
        middle = self.look_middle(F.max_pool2d(fine, 2, ceil_mode=True))
        wide = self.look_wide(F.max_pool2d(middle, 2, ceil_mode=True))
        x = self.build_middle(torch.cat([middle, _resize(wide, middle)], dim=1))
        x = self.build_fine(torch.cat([fine, _resize(x, fine)], dim=1))
        return self.head(x)


def save_tiles(seed: int = 0) -> None:
    """Cut random full-size tiles from every ARTeFACT painting, once."""
    TILES_DIR.mkdir(parents=True, exist_ok=True)
    for number, record in enumerate(r for r in read_index() if r.is_painting):
        path = TILES_DIR / f"{record.id}.npz"
        if path.exists():
            continue
        image, labels = load(record)
        rng = np.random.default_rng([seed, number])
        size = min(TILE, *labels.shape)
        corners = [
            (
                rng.integers(0, labels.shape[0] - size + 1),
                rng.integers(0, labels.shape[1] - size + 1),
            )
            for _ in range(TILES_PER_PAINTING)
        ]
        with whole_file(path) as file:
            np.savez(
                file,
                images=np.stack([image[y : y + size, x : x + size] for y, x in corners]),
                clean=np.stack([labels[y : y + size, x : x + size] == CLEAN for y, x in corners]),
            )


def read_tiles(paintings: list[str]) -> list[tuple[np.ndarray, np.ndarray]]:
    tiles = []
    for painting in paintings:
        with np.load(TILES_DIR / f"{painting}.npz") as saved:
            tiles += list(zip(saved["images"], saved["clean"], strict=True))
    return tiles


def make_crop(
    tiles: list[tuple[np.ndarray, np.ndarray]], rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A picture with drawn specks, where they are, and which pixels count.

    Real damage is left out, because we don't know whether there are specks on it.
    """
    image, clean = tiles[rng.integers(len(tiles))]
    top, left = rng.integers(0, np.array(clean.shape) - CROP + 1)
    area = np.s_[top : top + CROP, left : left + CROP]
    turns, flip = int(rng.integers(4)), rng.random() < 0.5
    picture, clean = np.rot90(image[area], turns), np.rot90(clean[area], turns)
    if flip:
        picture, clean = picture[:, ::-1], clean[:, ::-1]
    picture = picture.astype(np.float32) / 255 * rng.uniform(0.5, 1.2)
    picture, specks = add_specks(np.clip(picture, 0, 1), rng, chance=0.8)
    # Museum photos are JPEGs, which smear colour around small dots.
    picture = as_jpeg((picture * 255).round().astype(np.uint8), int(rng.integers(75, 98)))
    picture = picture.astype(np.float32) / 255
    return picture.transpose(2, 0, 1), specks[None], (clean | specks)[None]


def make_batch(tiles, rng: np.random.Generator) -> list[torch.Tensor]:
    parts = zip(*(make_crop(tiles, rng) for _ in range(BATCH)), strict=True)
    return [torch.from_numpy(np.stack(part).astype(np.float32)) for part in parts]


def speck_loss(logits: torch.Tensor, truth: torch.Tensor, scored: torch.Tensor) -> torch.Tensor:
    pixel = F.binary_cross_entropy_with_logits(
        logits, truth, reduction="none", pos_weight=torch.tensor(5.0)
    )
    chance = logits.sigmoid() * scored
    dice = 1 - (2 * (chance * truth).sum() + 1) / (chance.sum() + truth.sum() + 1)
    return (pixel * scored).sum() / scored.sum().clamp(min=1) + dice


def fit(tiles, steps: int, seed: int = 0, rate: float = 2e-3) -> SpeckNet:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SpeckNet().to(memory_format=torch.channels_last)
    optimiser = torch.optim.AdamW(model.parameters(), rate, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, rate, steps)
    started, recent = time.time(), []
    for step in range(1, steps + 1):
        image, truth, scored = make_batch(tiles, rng)
        loss = speck_loss(model(image.to(memory_format=torch.channels_last)), truth, scored)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()
        recent.append(loss.item())
        if step % 200 == 0 or step == steps:
            passed = time.time() - started
            print(f"  step {step}/{steps}  loss {np.mean(recent):.3f}  {passed:.0f} s", flush=True)
            recent = []
    return model.eval()


def find_specks(model: SpeckNet, image: np.ndarray) -> np.ndarray:
    """The chance, from 0 to 1, that each pixel of a full-size picture is part of a speck."""
    pixels = torch.from_numpy(image.astype(np.float32).transpose(2, 0, 1).copy() / 255)[None]
    with torch.inference_mode():
        return model(pixels).sigmoid()[0, 0].numpy()


def check_on_drawn_specks(model: SpeckNet, tiles, seed: int = 1, batches: int = 20) -> dict:
    """How many drawn specks are found on unseen paintings, and how often clean paint is flagged."""
    rng = np.random.default_rng(seed)
    found, total, flagged, clean = 0, 0, 0, 0
    for _ in range(batches):
        image, truth, scored = make_batch(tiles, rng)
        with torch.inference_mode():
            marked = (model(image).sigmoid() > 0.5).numpy()[:, 0]
        truth, scored = truth.numpy()[:, 0] > 0, scored.numpy()[:, 0] > 0
        for hit, speck, counts in zip(marked, truth, scored, strict=True):
            number, names = cv2.connectedComponents(speck.astype(np.uint8))
            total += number - 1
            found += len(np.unique(names[hit & speck]))
            away = counts & ~cv2.dilate(speck.astype(np.uint8), np.ones((5, 5))).astype(bool)
            flagged += int((hit & away).sum())
            clean += int(away.sum())
    return {"drawn_specks_found": found / total, "clean_paint_flagged": flagged / clean}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the speck model on drawn specks")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    save_tiles()
    folds = json.loads(SPLIT_PATH.read_text())["folds"]
    train = [i for n, ids in enumerate(folds) if n != HELD_OUT_FOLD for i in ids]
    model = fit(read_tiles(train), args.steps, args.seed)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), RUN_DIR / f"seed{args.seed}.pt")
    print(check_on_drawn_specks(model, read_tiles(folds[HELD_OUT_FOLD])))


if __name__ == "__main__":
    main()

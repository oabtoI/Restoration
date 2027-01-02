"""A small network that sees where paint is worn, and how much.

    python -m restoration.varnish.paintings   # the practice paintings, about 3 GB
    python -m restoration.wear.model

It reads DINOv2's description of the picture, the colours of a small copy, and how grainy each part
is. The grain matters: a small copy alone would blur away the very thing that sets wear apart.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from restoration.baselines.unusualness import load_model
from restoration.haze.colour import add_haze, random_colour, random_haze
from restoration.haze.model import RECIPE as HAZE_RECIPE
from restoration.haze.model import SIDE as LOOK_SIDE
from restoration.haze.model import _block, look
from restoration.jpeg import as_jpeg
from restoration.saved import check_made_from, whole_file
from restoration.varnish.paintings import read_group
from restoration.wear import colour as wear_colour
from restoration.wear.colour import add_wear, random_grey, random_wear, rub_through

RUN_DIR = Path("outputs/wear")
RECIPE = Path(__file__), wear_colour, *HAZE_RECIPE  # of the practice pictures
SIDE = 2 * LOOK_SIDE  # 672, enough to see the grain
OUT = 96
CLEAR_SHARE = 0.25  # practice pictures with no wear
HAZE_SHARE = 0.12  # practice pictures with white haze, which is not wear: it has its own model
RUBBED_SHARE, BOTH_SHARE = 0.35, 0.1  # of the worn ones: rubbed through, and rubbed and grey
GRAIN_SIZES = (1.0, 2.5, 6.0)


class WearNet(nn.Module):
    def __init__(self, features: int = 384, width: int = 48) -> None:
        super().__init__()
        self.meaning = nn.Sequential(nn.Conv2d(features, width, 1), nn.GELU(), nn.Dropout2d(0.1))
        self.surface = nn.Sequential(_block(3 + 2 * len(GRAIN_SIZES), 32), _block(32, 32))
        self.join = nn.Sequential(
            _block(width + 32, width),
            _block(width, width, 2),
            _block(width, width, 4),
            _block(width, width, 8),
            _block(width, width),
        )
        self.strength = nn.Conv2d(width, 1, 1)

    def forward(self, features: torch.Tensor, surface: torch.Tensor) -> torch.Tensor:
        """Strength from 0 to 1, batch x OUT x OUT."""
        meaning = F.interpolate(
            self.meaning(features), size=surface.shape[2:], mode="bilinear", align_corners=False
        )
        x = self.join(torch.cat([meaning, self.surface(surface)], dim=1))
        return torch.sigmoid(self.strength(x)[:, 0] - 2)


def surface(seen: np.ndarray) -> np.ndarray:
    """Colours and graininess of one SIDE x SIDE picture, as channels x OUT x OUT."""
    small = cv2.resize(seen, (OUT, OUT), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    grey = cv2.cvtColor(seen, cv2.COLOR_RGB2GRAY).astype(np.float32)
    maps, finer = [], grey
    for size in GRAIN_SIZES:
        broader = cv2.GaussianBlur(grey, (0, 0), size)
        detail = finer - broader
        finer = broader
        for value in (np.abs(detail), np.maximum(detail, 0) ** 2 - np.minimum(detail, 0) ** 2):
            pooled = cv2.resize(value, (OUT, OUT), interpolation=cv2.INTER_AREA)
            maps.append(np.sign(pooled) * np.log1p(np.abs(pooled)) / 3)
    return np.concatenate([small.transpose(2, 0, 1) - 0.5, np.stack(maps)]).astype(np.float32)


def make_example(painting: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Part of a painting with wear on it, and the strength of the wear."""
    height, width = painting.shape[:2]
    h, w = (int(side * rng.uniform(0.6, 1)) for side in (height, width))
    top, left = rng.integers(0, height - h + 1), rng.integers(0, width - w + 1)
    seen = cv2.resize(painting[top : top + h, left : left + w], (SIDE, SIDE), interpolation=3)
    if rng.random() < 0.5:
        seen = seen[:, ::-1].copy()
    strength, dice = np.zeros((SIDE, SIDE), np.float32), rng.random()
    if dice < HAZE_SHARE:
        seen = add_haze(seen, random_haze((SIDE, SIDE), rng), random_colour(rng))
    elif dice >= HAZE_SHARE + CLEAR_SHARE:
        strength = random_wear((SIDE, SIDE), rng)
        kind = rng.random()
        if kind < RUBBED_SHARE + BOTH_SHARE:
            strength *= rng.uniform(0.5, 0.9)
            seen = rub_through(seen, strength, rng)
        if kind >= RUBBED_SHARE:
            seen = add_wear(seen, strength, random_grey(rng), rng)
    elif rng.random() < 0.4:  # a noisy photo of healthy paint isn't wear either
        noise = rng.normal(0, rng.uniform(2, 7), (SIDE, SIDE, 1))
        seen = (seen + noise).clip(0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        seen = cv2.GaussianBlur(seen, (0, 0), rng.uniform(0.4, 1.1))
    if rng.random() < 0.5:
        seen = as_jpeg(seen, int(rng.integers(50, 95)))
    return seen, strength


def read_surface(backbone, pictures: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
    size = (LOOK_SIDE, LOOK_SIDE)
    small = np.stack([cv2.resize(p, size, interpolation=cv2.INTER_AREA) for p in pictures])
    features, _ = look(backbone, small)
    return features, torch.from_numpy(np.stack([surface(p) for p in pictures]))


def prepare_set(backbone, paintings: list[np.ndarray], count: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    parts: dict[str, list] = {"features": [], "surface": [], "strength": []}
    for start in range(0, count, 16):
        batch = [
            make_example(paintings[rng.integers(len(paintings))], rng)
            for _ in range(min(16, count - start))
        ]
        features, maps = read_surface(backbone, [seen for seen, _ in batch])
        parts["features"].append(features.half())
        parts["surface"].append(maps)
        targets = [cv2.resize(s, (OUT, OUT), interpolation=cv2.INTER_AREA) for _, s in batch]
        parts["strength"].append(torch.from_numpy(np.stack(targets)))
    return {name: torch.cat(values) for name, values in parts.items()}


def loss_for(model: WearNet, batch: dict) -> torch.Tensor:
    guess = model(batch["features"].float(), batch["surface"])
    return (guess - batch["strength"]).abs().mean()


def fit(train: dict, steps: int, seed: int, check=None, size: int = 16, rate: float = 2e-3):
    torch.manual_seed(seed)
    model = WearNet()
    optimiser = torch.optim.AdamW(model.parameters(), rate, weight_decay=0.03)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, rate, steps)
    started, recent = time.time(), []
    for step in range(1, steps + 1):
        rows = torch.randint(len(train["strength"]), (size,))
        loss = loss_for(model.train(), {k: v[rows] for k, v in train.items()})
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()
        recent.append(loss.item())
        if step % 200 == 0 or step == steps:
            unseen = f"  unseen {check(model.eval()):.4f}" if check else ""
            passed = time.time() - started
            print(f"step {step}  loss {np.mean(recent):.4f}{unseen}  {passed:.0f} s", flush=True)
            recent = []
    return model.eval()


def guess_wear(models: list[WearNet], backbone, image: np.ndarray) -> np.ndarray:
    """How worn the paint is at every pixel of the photo, from 0 to 1."""
    height, width = image.shape[:2]
    square = cv2.resize(image, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    batch = read_surface(backbone, [square, square[:, ::-1].copy()])
    with torch.inference_mode():
        guesses = [model(*batch) for model in models]
    both = torch.stack([(g[0] + g[1].flip(1)) / 2 for g in guesses]).mean(0)
    return cv2.resize(both.numpy(), (width, height), interpolation=cv2.INTER_CUBIC).clip(0, 1)


def load_models() -> list[WearNet]:
    models = []
    for path in sorted(RUN_DIR.glob("seed*.pt")):
        model = WearNet()
        model.load_state_dict(torch.load(path))
        models.append(model.eval())
    return models


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the wear model")
    parser.add_argument("--examples", type=int, default=3600)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    saved = RUN_DIR / f"pictures-{args.examples}-{args.seed}.pt"
    check_made_from(saved, *RECIPE)
    if not saved.exists():
        backbone, started = load_model(), time.time()
        train = prepare_set(backbone, list(read_group("train").values()), args.examples, args.seed)
        unseen = prepare_set(backbone, list(read_group("choose").values()), 320, 99)
        with whole_file(saved) as file:
            torch.save((train, unseen), file)
        print(f"{args.examples} practice pictures in {time.time() - started:.0f} s", flush=True)
    train, unseen = torch.load(saved, mmap=True)  # read as needed, since it is about 3 GB

    def check(model: WearNet) -> float:
        with torch.inference_mode():
            return loss_for(model, unseen).item()

    model = fit(train, args.steps, args.seed, check)
    torch.save(model.state_dict(), RUN_DIR / f"seed{args.seed}.pt")


if __name__ == "__main__":
    main()

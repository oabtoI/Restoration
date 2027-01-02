"""A small network that sees where a white haze lies over a painting, and how thick it is.

    python -m restoration.varnish.paintings   # the practice paintings, about 3 GB
    python -m restoration.haze.model

It never paints anything. It guesses the haze, and fixed maths lifts it off (see `colour.py`), so
paint that still shows through is recovered and not invented. It reads DINOv2's description of the
picture, which helps to tell a white cloud or collar from haze, and the colours of a small copy.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from restoration import jpeg
from restoration.baselines import unusualness
from restoration.baselines.unusualness import MEAN, PATCH, STD, load_model
from restoration.haze import colour as haze_colour
from restoration.haze.colour import add_cracks, add_haze, random_colour, random_haze
from restoration.jpeg import as_jpeg
from restoration.saved import check_made_from, whole_file
from restoration.varnish.paintings import LIST_PATH, read_group

RUN_DIR = Path("outputs/haze")
RECIPE = Path(__file__), haze_colour, jpeg, unusualness, LIST_PATH  # of the practice pictures
CELLS = 24  # DINOv2 patches along each side
SIDE = CELLS * PATCH  # 336
OUT = 72  # the haze map's own size. Haze is soft, so this is enough
CLEAR_SHARE = 0.25  # practice pictures without haze, so it learns to say "none"
CRACKED_SHARE = 0.5
GUESSABLE = 0.85  # above this strength, recovered colours are mostly noise


class HazeNet(nn.Module):
    def __init__(self, features: int = 384, width: int = 48) -> None:
        super().__init__()
        self.meaning = nn.Sequential(nn.Conv2d(features, width, 1), nn.GELU(), nn.Dropout2d(0.1))
        self.colours = nn.Sequential(_block(3, 32), _block(32, 32))
        self.join = nn.Sequential(
            _block(width + 32, width),
            _block(width, width, 2),
            _block(width, width, 4),
            _block(width, width, 8),
            _block(width, width),
        )
        self.strength = nn.Conv2d(width, 1, 1)
        self.tint = nn.Linear(width, 3)

    def forward(self, features: torch.Tensor, small: torch.Tensor):
        """Strength (batch x OUT x OUT) and haze colour (batch x 3, from 0 to 1)."""
        meaning = F.interpolate(
            self.meaning(features), size=small.shape[2:], mode="bilinear", align_corners=False
        )
        x = self.join(torch.cat([meaning, self.colours(small - 0.5)], dim=1))
        strength = torch.sigmoid(self.strength(x)[:, 0] - 2)
        weight = strength[:, None] + 1e-3
        pooled = (x * weight).sum((2, 3)) / weight.sum((2, 3))
        return strength, 0.7 + 0.3 * torch.sigmoid(self.tint(pooled))


def _block(inputs: int, outputs: int, spread: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=spread, dilation=spread, bias=False),
        nn.GroupNorm(8, outputs),
        nn.GELU(),
    )


def make_example(painting: np.ndarray, rng: np.random.Generator):
    """A random part of a painting with haze on it: the picture, the clean one, strength, colour."""
    height, width = painting.shape[:2]
    h, w = (int(side * rng.uniform(0.55, 1)) for side in (height, width))
    top, left = rng.integers(0, height - h + 1), rng.integers(0, width - w + 1)
    clean = cv2.resize(painting[top : top + h, left : left + w], (SIDE, SIDE), interpolation=3)
    if rng.random() < 0.5:
        clean = clean[:, ::-1].copy()
    colour, strength = random_colour(rng), np.zeros((SIDE, SIDE), np.float32)
    if rng.random() >= CLEAR_SHARE:
        strength = random_haze((SIDE, SIDE), rng).astype(np.float32)
    seen = add_haze(clean, strength, colour)
    if rng.random() < CRACKED_SHARE:
        # Sometimes the cracks are in clear paint, so cracks alone don't give haze away.
        area = strength > 0.2 if rng.random() < 0.6 else random_haze((SIDE, SIDE), rng) > 0.3
        seen, _ = add_cracks(seen, area, rng)
    if rng.random() < 0.5:
        seen = as_jpeg(seen, int(rng.integers(50, 95)))
    return seen, clean, strength, colour / 255


def look(backbone, seen: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """DINOv2's description and a small copy, for a batch of SIDE x SIDE pictures."""
    pixels = torch.from_numpy(((seen / np.float32(255) - MEAN) / STD).transpose(0, 3, 1, 2).copy())
    with torch.inference_mode():
        tokens = backbone(pixel_values=pixels, interpolate_pos_encoding=True).last_hidden_state
    features = F.normalize(tokens[:, 1:], dim=-1) * 20
    features = features.transpose(1, 2).reshape(len(seen), -1, CELLS, CELLS)
    return features.clone(), small_copies(seen)


def small_copies(images: np.ndarray) -> torch.Tensor:
    small = [cv2.resize(i, (OUT, OUT), interpolation=cv2.INTER_AREA) for i in images]
    return torch.from_numpy(np.stack(small).astype(np.float32).transpose(0, 3, 1, 2).copy() / 255)


def prepare_set(backbone, paintings: list[np.ndarray], count: int, seed: int) -> dict:
    """Make practice pictures and keep only what training needs."""
    rng = np.random.default_rng(seed)
    parts: dict[str, list] = {k: [] for k in ("features", "small", "clean", "strength", "colour")}
    for start in range(0, count, 16):
        batch = [
            make_example(paintings[rng.integers(len(paintings))], rng)
            for _ in range(min(16, count - start))
        ]
        seen, clean, strength, colour = (np.stack(side) for side in zip(*batch, strict=True))
        features, small = look(backbone, seen)
        parts["features"].append(features.half())
        parts["small"].append(small)
        parts["clean"].append(small_copies(clean))
        full = torch.from_numpy(strength)[:, None]
        parts["strength"].append(F.interpolate(full, size=(OUT, OUT), mode="area")[:, 0])
        parts["colour"].append(torch.from_numpy(colour.astype(np.float32)))
    return {name: torch.cat(values) for name, values in parts.items()}


def loss_for(model: HazeNet, batch: dict) -> torch.Tensor:
    strength, colour = model(batch["features"].float(), batch["small"])
    wrong = (strength - batch["strength"]).abs().mean()
    s, tint = strength[:, None].clamp(max=0.95), colour[:, :, None, None]
    paint = ((batch["small"] - s * tint) / (1 - s)).clamp(-0.2, 1.2)
    guessable = (batch["strength"] < GUESSABLE).float()[:, None]
    return wrong + ((paint - batch["clean"]).abs() * guessable).mean()


def fit(train: dict, steps: int, seed: int, check=None, size: int = 16, rate: float = 2e-3):
    torch.manual_seed(seed)
    model = HazeNet()
    optimiser = torch.optim.AdamW(model.parameters(), rate, weight_decay=0.03)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, rate, steps)
    started, recent = time.time(), []
    for step in range(1, steps + 1):
        rows = torch.randint(len(train["small"]), (size,))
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


def guess_haze(model: HazeNet, backbone, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Strength at every pixel of the photo, and the haze's colour from 0 to 255."""
    height, width = image.shape[:2]
    square = cv2.resize(image, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    flipped = square[:, ::-1]
    with torch.inference_mode():
        strength, colour = model(*look(backbone, np.stack([square, flipped])))
        both = (strength[0] + strength[1].flip(1)) / 2
    large = cv2.resize(both.numpy(), (width, height), interpolation=cv2.INTER_CUBIC)
    return large.clip(0, 1), colour.mean(0).numpy() * 255


def load_models() -> list[HazeNet]:
    models = []
    for path in sorted(RUN_DIR.glob("seed*.pt")):
        model = HazeNet()
        model.load_state_dict(torch.load(path))
        models.append(model.eval())
    return models


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the haze model")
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
    train, unseen = torch.load(saved)

    def check(model: HazeNet) -> float:
        with torch.inference_mode():
            return loss_for(model, unseen).item()

    model = fit(train, args.steps, args.seed, check)
    torch.save(model.state_dict(), RUN_DIR / f"seed{args.seed}.pt")


if __name__ == "__main__":
    main()

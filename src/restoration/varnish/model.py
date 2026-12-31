"""A small network that looks at a photo and describes the varnish on it.

    python -m restoration.varnish.model

It never paints anything. It only guesses four numbers (see `Varnish`), and fixed maths does the
rest, so it can't invent details, and a person can turn its suggestion up or down.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from restoration.varnish.colour import HAZE_COLOUR, Varnish, add_varnish, random_varnish, uneven
from restoration.varnish.paintings import read_group

RUN_DIR = Path("outputs/varnish")
SIDE, BATCH = 128, 32
NO_VARNISH_SHARE = 0.25  # training photos left as they are, so it learns to say "none"
BRIGHTNESS_STEPS = 16


class VarnishNet(nn.Module):
    def __init__(self, width: int = 24) -> None:
        super().__init__()
        sizes = [6, width, 2 * width, 4 * width, 6 * width]
        self.look = nn.Sequential(*[_shrink(a, b) for a, b in zip(sizes, sizes[1:], strict=False)])
        self.decide = nn.Sequential(
            nn.Linear(2 * sizes[-1] + 3 * BRIGHTNESS_STEPS, 96),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(96, 4),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Pictures from 0 to 1 in, and depth, red, green and haze out."""
        average = image.mean(dim=(2, 3), keepdim=True).expand_as(image)
        x = self.look(torch.cat([image, average], dim=1) - 0.5)
        colours = torch.sort(image[:, :, ::4, ::4].flatten(2), dim=2).values
        colours = F.adaptive_avg_pool1d(colours, BRIGHTNESS_STEPS).flatten(1)
        out = self.decide(torch.cat([x.mean((2, 3)), x.amax((2, 3)), colours], dim=1))
        depth = 2 * torch.sigmoid(out[:, 0] - 1)
        red = 0.25 * torch.sigmoid(out[:, 1])
        green = 0.2 + 0.35 * torch.sigmoid(out[:, 2])
        haze = 0.04 * torch.sigmoid(out[:, 3] - 1)
        return torch.stack([depth, red, green, haze], dim=1)


def _shrink(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, stride=2, padding=1, bias=False),
        nn.GroupNorm(8, outputs),
        nn.ReLU(inplace=True),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
        nn.GroupNorm(8, outputs),
        nn.ReLU(inplace=True),
    )


def shrink_photo(image: np.ndarray) -> np.ndarray:
    return cv2.resize(image, (SIDE, SIDE), interpolation=cv2.INTER_AREA)


def make_pair(image: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """A random part of a painting, with varnish on it and without."""
    height, width = image.shape[:2]
    h, w = (int(side * rng.uniform(0.6, 1)) for side in (height, width))
    top, left = rng.integers(0, height - h + 1), rng.integers(0, width - w + 1)
    clean = shrink_photo(image[top : top + h, left : left + w])
    if rng.random() < 0.5:
        clean = clean[:, ::-1]
    if rng.random() < NO_VARNISH_SHARE:
        return clean, clean
    return add_varnish(clean, random_varnish(rng), uneven((SIDE, SIDE), rng)), clean


def make_batch(images: list[np.ndarray], rng: np.random.Generator, size: int = BATCH):
    pairs = [make_pair(images[rng.integers(len(images))], rng) for _ in range(size)]
    return [_to_tensor(np.stack(side)) for side in zip(*pairs, strict=True)]


def _to_tensor(images: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(images.astype(np.float32).transpose(0, 3, 1, 2).copy() / 255)


def to_light(srgb: torch.Tensor) -> torch.Tensor:
    return torch.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def undo(image: torch.Tensor, numbers: torch.Tensor) -> torch.Tensor:
    """`colour.remove_varnish` for a batch, so the network can learn from its result."""
    depth, red, green, haze = (n[:, None, None, None] for n in numbers.unbind(1))
    swallowed = torch.cat([red, green, torch.ones_like(red)], dim=1)
    tint = torch.from_numpy(HAZE_COLOUR)[None, :, None, None]
    light = (to_light(image) - haze * tint) / (1 - haze) * torch.exp(depth * swallowed)
    return light


def to_lab(light: torch.Tensor) -> torch.Tensor:
    matrix = torch.tensor(
        [[0.4339, 0.3762, 0.1899], [0.2126, 0.7152, 0.0722], [0.0178, 0.1095, 0.8727]]
    )
    xyz = torch.einsum("ij,bjhw->bihw", matrix, light.clamp(0, 1))
    f = torch.where(xyz > 0.008856, xyz.clamp(min=0.008856) ** (1 / 3), 7.787 * xyz + 16 / 116)
    x, y, z = f.unbind(1)
    return torch.stack([116 * y - 16, 500 * (x - y), 200 * (y - z)], dim=1)


def loss_for(model: VarnishNet, seen: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
    """The average colour error left after undoing the varnish, in Lab units."""
    fixed = to_lab(undo(seen, model(seen)))
    return ((fixed - to_lab(to_light(clean))).pow(2).sum(1) + 0.01).sqrt().mean()


def fit(images: list[np.ndarray], steps: int, seed: int = 0, rate: float = 1.5e-3, check=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = VarnishNet()
    optimiser = torch.optim.AdamW(model.parameters(), rate, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, rate, steps)
    started, recent = time.time(), []
    for step in range(1, steps + 1):
        loss = loss_for(model.train(), *make_batch(images, rng))
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()
        recent.append(loss.item())
        if step % 250 == 0 or step == steps:
            unseen = f"  unseen {check(model.eval()):.2f}" if check else ""
            passed = time.time() - started
            print(f"  step {step}  loss {np.mean(recent):.2f}{unseen}  {passed:.0f} s", flush=True)
            recent = []
    return model.eval()


def guess_varnish(models: list[VarnishNet], image: np.ndarray) -> Varnish:
    """The average guess of several trained networks."""
    batch = _to_tensor(shrink_photo(image)[None])
    with torch.inference_mode():
        numbers = torch.stack([model(batch)[0] for model in models]).mean(0).tolist()
    depth, red, green, haze = numbers
    return Varnish(depth, red, green, haze)


def load_models() -> list[VarnishNet]:
    models = []
    for path in sorted(RUN_DIR.glob("seed*.pt")):
        model = VarnishNet()
        model.load_state_dict(torch.load(path))
        models.append(model.eval())
    return models


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the varnish model")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    train = list(read_group("train").values())
    unseen = make_batch(list(read_group("choose").values()), np.random.default_rng(99), 256)

    def check(model: VarnishNet) -> float:
        with torch.inference_mode():
            return loss_for(model, *unseen).item()

    print(f"{len(train)} training paintings")
    model = fit(train, args.steps, args.seed, check=check)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), RUN_DIR / f"seed{args.seed}.pt")


if __name__ == "__main__":
    main()

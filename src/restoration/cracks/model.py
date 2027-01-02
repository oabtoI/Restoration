"""A small network that tells cracks from painted strokes by their shape.

    python -m restoration.cracks.model --seed 0    # about 80 minutes on a free Kaggle GPU

The damage model reads DINOv2's description of a painting, which is coarse. It sees that an area
is cracked, and then marks all of it, including what is painted there. This network sees every
pixel, so it can say where the cracks in such an area are. On its own it misses too much damage.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from restoration.cracks.practice import CRACK, STROKE, UNSURE, WORK_DIR
from restoration.second_look.strokes import at_side

LONGEST = 1400  # pixels of the photo when it is searched
AGREES = 0.2  # with a score above this, it agrees that something is a crack
AROUND = 101  # pixels at the size used by `strokes`: a square this wide
CROWDED = 0.35  # is crowded with marks when they cover more than this share of it
SLAB = 22  # pixels at that size: marks that follow cracks are nowhere twice this wide
NEAR = 62  # and further than this from the middle of a solid slab, marks are trusted
STEP = 16  # sides have to be a multiple of this


class CrackNet(nn.Module):
    """Two answers for each pixel: is it a crack, and is it a painted stroke?"""

    def __init__(self, width: int = 24) -> None:
        super().__init__()
        widths = [width * n for n in (1, 2, 3, 4, 5)]
        self.down = nn.ModuleList(
            _block(a, b) for a, b in zip([3, *widths[:-1]], widths, strict=True)
        )
        self.up = nn.ModuleList(
            _block(below + here, here) for here, below in zip(widths[:-1], widths[1:], strict=True)
        )
        self.out = nn.Conv2d(width, 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Blue, green and red from 0 to 255 in, and two maps before the sigmoid out."""
        x, kept = (x / 255 - 0.45) / 0.25, []
        for level, step in enumerate(self.down):
            x = step(F.max_pool2d(x, 2) if level else x)
            kept.append(x)
        for level in (3, 2, 1, 0):
            larger = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = self.up[level](torch.cat([larger, kept[level]], 1))
        return self.out(x)


def _block(before: int, after: int) -> nn.Sequential:
    layers = []
    for channels in (before, after):
        layers += [nn.Conv2d(channels, after, 3, padding=1, bias=False), nn.BatchNorm2d(after)]
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


@torch.inference_mode()
def find_cracks(models: list[CrackNet], image: np.ndarray) -> np.ndarray:
    """How sure the models are, on average, that each pixel of an RGB photo is on a crack."""
    height, width = image.shape[:2]
    scale = min(1, LONGEST / max(height, width))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA) if scale < 1 else image
    x = torch.from_numpy(small[..., ::-1].copy()).permute(2, 0, 1)[None].float()
    x = F.pad(x, (0, -size[0] % STEP, 0, -size[1] % STEP), mode="replicate")
    found = np.mean([m(x).sigmoid()[0, 0, : size[1], : size[0]].numpy() for m in models], axis=0)
    return cv2.resize(cv2.dilate(found, np.ones((3, 3), np.uint8)), (width, height))


def crowded(marked: np.ndarray) -> np.ndarray:
    """True where marks cover so much around a pixel that they no longer follow the cracks.

    A painting with many wide cracks is full of marks too, but those are bands along the cracks.
    So there has to be a solid slab of marks nearby as well.
    """
    small = (at_side(marked.astype(np.uint8) * 255) > 127).astype(np.uint8)
    edged = cv2.copyMakeBorder(small, 1, 1, 1, 1, cv2.BORDER_CONSTANT)
    solid = cv2.distanceTransform(edged, cv2.DIST_L2, 5)[1:-1, 1:-1] > SLAB
    if not solid.any():
        return np.zeros(marked.shape, bool)
    near = cv2.distanceTransform((~solid).astype(np.uint8), cv2.DIST_L2, 5) <= NEAR
    full = cv2.blur(small.astype(np.float32), (AROUND, AROUND)) >= CROWDED
    size = marked.shape[::-1]
    return cv2.resize((near & full).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0


def loss_of(guess: torch.Tensor, answer: torch.Tensor) -> torch.Tensor:
    """Brushwork nobody labelled is never a crack, but it may well be a stroke."""
    total = 0
    for n, kind in enumerate((CRACK, STROKE)):
        wanted = (answer == kind).float()
        counts = (torch.ones_like(answer) if kind == CRACK else answer != UNSURE).float()
        each = F.binary_cross_entropy_with_logits(guess[:, n], wanted, reduction="none")
        chance = guess[:, n].sigmoid() * counts
        overlap = (2 * (chance * wanted).sum() + 1) / (chance.sum() + wanted.sum() + 1)
        total = total + (each * counts).sum() / counts.sum() + 1 - overlap
    return total


def train(seed: int, steps: int, batch: int, folder: Path = WORK_DIR) -> Path:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    chance = torch.Generator().manual_seed(seed)
    pictures, answers = (np.load(folder / f"train-{name}.npy", mmap_mode="r") for name in "xy")
    model = CrackNet().to(device)
    optimiser = torch.optim.AdamW(model.parameters(), 3e-3, weight_decay=1e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(optimiser, 3e-3, steps)
    started = time.time()
    for step in range(1, steps + 1):
        picks = np.sort(torch.randint(len(pictures), (batch,), generator=chance).numpy())
        x = torch.from_numpy(pictures[picks]).to(device).permute(0, 3, 1, 2).float()
        y = torch.from_numpy(answers[picks]).to(device).long()
        turns = int(torch.randint(4, (), generator=chance))
        x, y = torch.rot90(x, turns, (2, 3)), torch.rot90(y, turns, (1, 2))
        if torch.rand((), generator=chance) < 0.5:
            x, y = x.flip(3), y.flip(2)
        loss = loss_of(model(_recolour(x, chance)), y)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        plan.step()
        if step % max(1, steps // 20) == 0:
            print(f"step {step}, loss {loss.item():.3f}, {time.time() - started:.0f} s", flush=True)
    path = folder / f"seed{seed}.pt"
    torch.save(model.cpu().state_dict(), path)
    return path


def _recolour(x: torch.Tensor, chance: torch.Generator) -> torch.Tensor:
    gain = 1 + 0.25 * (torch.rand(len(x), 3, 1, 1, generator=chance) - 0.5)
    light = 40 * (torch.rand(len(x), 1, 1, 1, generator=chance) - 0.5)
    return (x * gain.to(x.device) + light.to(x.device)).clip(0, 255)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the crack model")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=16000)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    print("Saved", train(args.seed, args.steps, args.batch))


if __name__ == "__main__":
    main()

"""Bring out paint that survives under pale or grey wear, and say how sure that is.

    python -m restoration.varnish.paintings   # the practice paintings, about 3 GB
    python -m restoration.style.recover       # train, about half an hour without a GPU

A small network sees a damaged area and the good paint around it, and works out the broad colours
that were there. It also says how far off it may be at every spot. Where paint shows through the
wear it is sure. Where nothing shows it isn't, and only there should anything be made up.

It learns from Met paintings with made-up wear, so the true answer is always known.
"""

import argparse
import math
import time
from dataclasses import dataclass
from functools import lru_cache
from itertools import islice
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from restoration.haze import colour as haze_colour
from restoration.haze.colour import _noise
from restoration.saved import check_made_from, whole_file
from restoration.varnish.colour import to_lab
from restoration.varnish.paintings import LIST_PATH, read_group
from restoration.wear import colour as wear_colour
from restoration.wear.colour import add_wear, random_wear, rub_through

WEIGHTS = Path(__file__).parents[1] / "app" / "weights" / "recover.pt"
PROGRESS = Path("outputs/recover/progress.pt")
RECIPE = Path(__file__), haze_colour, wear_colour, LIST_PATH
WORKERS = 2
SIDE = 256  # practice pictures
LONGEST = 384  # the damaged part is looked at in this size
SOFT = 1.5  # pixels. Finer detail than this isn't promised, because wear hides it
MULTIPLE = 32
FOUND, LOST = 4.0, 14.0  # expected error in Lab: fully trusted below the first, not past the second
SCALE = np.array([50, 25, 25], np.float32)  # brings Lab colours to about -1 to 1
RESERVED = {  # kept for tests elsewhere in this project
    *(11979, 232204, 236111, 435828, 437558, 437850, 459014, 459022, 547768, 547859),
    *(10795, 12696, 10093, 11058, 11082, 11239, 12978, 436703, 437439, 438389),
}


@dataclass(frozen=True)
class Recovered:
    """What a damaged area looked like, without its finest detail."""

    picture: np.ndarray  # the photo, with the broad colours that were found put into the area
    sure: np.ndarray  # height x width, 1 where paint clearly shows through and 0 where none does


class RecoverNet(nn.Module):
    """A U-Net. In: the picture as Lab, and where it is damaged. Out: colours, and doubt."""

    def __init__(self, widths: tuple[int, ...] = (48, 96, 144, 192)) -> None:
        super().__init__()
        inputs = (16, *widths[:-1])  # two by two pixels at a time, for speed
        self.down = nn.ModuleList(_pair(i, o) for i, o in zip(inputs, widths, strict=True))
        self.deep = nn.Sequential(_pair(widths[-1], widths[-1]), _pair(widths[-1], widths[-1], 2))
        backwards = widths[::-1]
        self.up = nn.ModuleList(
            _pair(i + o, o) for i, o in zip((widths[-1], *backwards), backwards, strict=False)
        )
        self.last = nn.Conv2d(widths[0], 4, 1)

    def forward(self, seen: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x, kept = F.pixel_unshuffle(seen, 2), []
        for block in self.down:
            x = block(x)
            kept.append(x)
            x = F.max_pool2d(x, 2)
        x = self.deep(x)
        for block, skip in zip(self.up, reversed(kept), strict=True):
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            x = block(torch.cat([x, skip], dim=1))
        out = F.interpolate(self.last(x), scale_factor=2, mode="bilinear", align_corners=False)
        broad = F.avg_pool2d(seen[:, :3], 5, 1, 2, count_include_pad=False)
        return broad + out[:, :3], out[:, 3:].clamp(-5, 2)  # the second is a log of the error


def _pair(inputs: int, outputs: int, spread: int = 1) -> nn.Sequential:
    layers = []
    for i in (inputs, outputs):
        layers += [
            nn.Conv2d(i, outputs, 3, padding=spread, dilation=spread, bias=False),
            nn.GroupNorm(8, outputs),
            nn.GELU(),
        ]
    return nn.Sequential(*layers)


def make_example(painting: np.ndarray, rng: np.random.Generator):
    """A damaged part of a painting, the damaged area, and the part as it really was."""
    height, width = painting.shape[:2]
    side = int(min(height, width, SIDE * np.exp(rng.uniform(np.log(0.6), np.log(1.8)))))
    top, left = rng.integers(0, height - side + 1), rng.integers(0, width - side + 1)
    real = cv2.resize(
        painting[top : top + side, left : left + side], (SIDE, SIDE), interpolation=cv2.INTER_AREA
    )
    if rng.random() < 0.5:
        real = real[:, ::-1].copy()
    return damage(real, rng) + (real,)


def damage(real: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Uneven wear in one area: almost sound in places, and with nothing left in others."""
    shape = real.shape[:2]
    y, x = np.mgrid[: shape[0], : shape[1]].astype(np.float32) / max(shape)
    away = np.hypot(
        (y - rng.uniform(0.2, 0.8)) / rng.uniform(0.2, 0.5),
        (x - rng.uniform(0.2, 0.8)) / rng.uniform(0.2, 0.5),
    )
    area = away + 0.25 * _noise(shape, shape[0] / 4, rng) < 1
    if area.mean() < 0.03:
        area[shape[0] // 4 : shape[0] // 2, shape[1] // 4 : shape[1] // 2] = True
    return wear_area(real, area, rng), area


def wear_area(real: np.ndarray, area: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Grey or white wear over the paint, bare canvas showing through it, or both."""
    shape = real.shape[:2]
    broad = rng.uniform(0.35, 0.85) + rng.uniform(0.05, 0.3) * _noise(shape, shape[0] / 6, rng)
    broad += rng.uniform(0, 0.25) * _noise(shape, shape[0] / 25, rng)
    broad = broad.clip(0.05, 0.96).astype(np.float32)
    warm = np.array([8, 0, -8], np.float32) * np.float32(rng.uniform(-1, 1))
    grey, kind, seen = rng.uniform(85, 220) + warm, rng.random(), real
    if kind < 0.6:
        seen = _rub(seen, broad, rng)
    if kind > 0.4:
        seen = add_wear(seen, broad if kind >= 0.6 else broad * rng.uniform(0.2, 0.8), grey, rng)
    seen = np.where(area[..., None], seen, real)
    if rng.random() < 0.4:  # the paint around the area is rarely perfect either
        around = 0.5 * random_wear(shape, rng) * ~area
        seen = np.where(area[..., None], seen, add_wear(seen, around, grey, rng))
    return seen


def _rub(real: np.ndarray, share: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Bare spots as `rub_through` makes them, from fine threads up to patches a few times wider."""
    height, width = share.shape
    coarse = float(np.exp(rng.uniform(0, np.log(3))))
    size = round(width / coarse), round(height / coarse)
    less = cv2.resize(share, size, interpolation=cv2.INTER_AREA)
    mark = np.zeros((*size[::-1], 3), np.uint8)
    # Rub black paint, to see where the layer below shows and what colour it is.
    rubbed = rub_through(mark, less, rng).astype(np.float32)
    layer = rubbed[rubbed.sum(2) >= np.quantile(rubbed.sum(2), 0.95)].mean(0).clip(1)
    bare = cv2.resize((rubbed / layer).mean(2).clip(0, 1), (width, height))[..., None]
    grain = 1 + 0.06 * _noise(share.shape, 1.5, rng)[..., None]
    # Canvas, wood and old primer run from white through tan to brown.
    blue = rng.uniform(0.55, 1)
    tan = np.array([1, (1 + blue) / 2 + rng.uniform(-0.03, 0.03), blue], np.float32)
    below = rng.uniform(70, 235) * tan * grain
    return (real * (1 - bare) + below * bare).clip(0, 255).round().astype(np.uint8)


def as_input(picture: np.ndarray, area: np.ndarray) -> torch.Tensor:
    lab = to_lab(picture) / SCALE - np.array([1, 0, 0], np.float32)
    return torch.from_numpy(np.dstack([lab, area]).astype(np.float32)).permute(2, 0, 1)


def soft(picture: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(picture, (0, 0), SOFT)


class _Practice(torch.utils.data.IterableDataset):
    def __init__(self, paintings: list[np.ndarray], seed: int, count: int) -> None:
        self.paintings, self.seed, self.count = paintings, seed, count

    def __iter__(self):
        worker = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, worker.id if worker else 0])
        for _ in range(self.count // (worker.num_workers if worker else 1)):
            seen, area, real = make_example(self.paintings[rng.integers(len(self.paintings))], rng)
            yield as_input(seen, area), as_input(soft(real), area)[:3]


def loss(colours, doubt, answer, area) -> torch.Tensor:
    """Being wrong costs more where the network said it was sure."""
    miss = ((colours - answer) ** 2).mean(1, keepdim=True)
    each = miss * torch.exp(-doubt) + doubt
    return (each * area).sum() / area.sum()


def train(steps: int, batch: int, seed: int = 0, resume: Path = PROGRESS) -> RecoverNet:
    """Train, saving as it goes. If it stops, the same command goes on from there.

    Delete `resume` once the result is kept, or the next run has nothing left to do.
    """
    check_made_from(resume, *RECIPE, steps, batch, seed)
    torch.manual_seed(seed)
    cv2.setNumThreads(0)  # its threads would freeze the worker processes started below
    paintings = [image for n, image in read_group("train").items() if n not in RESERVED]
    checks = [image for n, image in read_group("choose").items() if n not in RESERVED]
    data = torch.utils.data.DataLoader(
        _Practice(paintings, seed, 0), batch_size=batch, num_workers=WORKERS, drop_last=True
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = RecoverNet().to(device, memory_format=torch.channels_last)
    steering = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=0.02)
    pace = torch.optim.lr_scheduler.OneCycleLR(steering, 2e-3, total_steps=steps, pct_start=0.1)
    done = 0
    if resume.exists():
        saved = torch.load(resume, map_location=device)
        done = saved["done"]
        model.load_state_dict(saved["model"])
        steering.load_state_dict(saved["steering"])
        pace.load_state_dict(saved["pace"])
        data.dataset.seed = seed + done  # other examples than before
        print(f"Going on from step {done}", flush=True)
    # Each worker fills whole batches by itself, so they make the same number, and enough together.
    data.dataset.count = math.ceil((steps - done) / WORKERS) * WORKERS * batch
    started, recent = time.time(), []
    for step, (seen, answer) in enumerate(islice(data, steps - done), done + 1):
        seen, answer = seen.to(device, memory_format=torch.channels_last), answer.to(device)
        with torch.autocast(device, torch.bfloat16):
            colours, doubt = model(seen)
        cost = loss(colours.float(), doubt.float(), answer, seen[:, 3:])
        steering.zero_grad()
        cost.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        steering.step()
        pace.step()
        recent.append(cost.item())
        if step % 200 == 0 or step == steps:
            error, before = check(model, checks)
            print(
                f"{step}/{steps} {time.time() - started:.0f}s loss {np.mean(recent):.3f} "
                f"colour error {error:.2f}, left as it is {before:.2f}",
                flush=True,
            )
            recent.clear()
            parts = {"model": model, "steering": steering, "pace": pace}
            states = {name: part.state_dict() for name, part in parts.items()}
            with whole_file(resume) as file:
                torch.save(states | {"done": step}, file)
    return model


def check(model: RecoverNet, paintings: list[np.ndarray], count: int = 60) -> tuple[float, float]:
    rng, errors = np.random.default_rng(5), []
    for n in range(count):
        seen, area, real = make_example(paintings[n % len(paintings)], rng)
        found, _ = _look(model, seen, area)
        truth = to_lab(soft(real))
        errors.append(
            [np.linalg.norm(x - truth, axis=2)[area].mean() for x in (found, to_lab(soft(seen)))]
        )
    return tuple(np.mean(errors, axis=0).tolist())


def _look(model: RecoverNet, picture: np.ndarray, area: np.ndarray):
    """Colours as Lab, and how far off each may be. Sides must divide by MULTIPLE."""
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        colours, doubt = model(as_input(picture, area)[None].to(device))
    model.train()
    lab = (colours[0].permute(1, 2, 0).cpu().numpy() + np.array([1, 0, 0], np.float32)) * SCALE
    return lab, np.exp(doubt[0, 0].cpu().numpy() / 2) * SCALE[0]


@lru_cache(maxsize=1)
def load() -> RecoverNet:
    model = RecoverNet()
    weights = torch.load(WEIGHTS, map_location="cpu")
    model.load_state_dict({name: value.float() for name, value in weights.items()})
    return model.eval()


def recover(photo: np.ndarray, area: np.ndarray, model: RecoverNet | None = None) -> Recovered:
    """Work out the paint under the wear in `area`. Nothing outside it changes."""
    sure = np.zeros(area.shape, np.float32)
    if not area.any():
        return Recovered(photo.copy(), sure)
    model = model or load()
    ys, xs = np.where(area)
    room = round(0.25 * max(np.ptp(ys), np.ptp(xs)) + MULTIPLE)
    view = (
        slice(max(0, ys.min() - room), ys.max() + 1 + room),
        slice(max(0, xs.min() - room), xs.max() + 1 + room),
    )
    part, inside = photo[view], area[view]
    height, width = inside.shape
    scale = LONGEST / max(height, width)
    size = tuple(max(1, round(n * scale / MULTIPLE)) * MULTIPLE for n in (width, height))
    way = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    small = cv2.resize(part, size, interpolation=way)
    small_area = cv2.resize(inside.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    lab, miss = _look(model, small, small_area)
    lab = cv2.resize(lab, (width, height), interpolation=cv2.INTER_CUBIC)
    miss = cv2.resize(cv2.GaussianBlur(miss, (0, 0), 2), (width, height))
    lab[..., 0] = lab[..., 0].clip(0, 100)
    rgb = (cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2RGB) * 255).clip(0, 255).round()
    picture = photo.copy()
    picture[view][inside] = rgb.astype(np.uint8)[inside]
    sure[view] = np.where(inside, ((LOST - miss) / (LOST - FOUND)).clip(0, 1), 0)
    return Recovered(picture, sure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the network that sees through wear")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch", type=int, default=12)
    given = parser.parse_args()
    model = train(given.steps, given.batch)
    torch.save({name: value.half() for name, value in model.state_dict().items()}, WEIGHTS)
    PROGRESS.unlink(missing_ok=True)


if __name__ == "__main__":
    main()

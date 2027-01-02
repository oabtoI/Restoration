"""A separate model that looks for dirt and stains.

    python -m restoration.detector.stains --prepare   # about 20 minutes, after detector.others
    python -m restoration.detector.stains --name real_and_drawn
    python -m restoration.detector.stains --name real_only --no-drawn

Only ten paintings in ARTeFACT have dirt or stains, too few to learn from, so they are all kept for
the test. The model learns from photos, drawings, manuscripts and so on, which have many more, and
from stains we drew on well-kept paintings.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from restoration.baselines.unusualness import MEAN, PATCH, STD, load_model
from restoration.data.artefact import Record, read_index
from restoration.detector.healthy import LIST_PATH, read_healthy, well_kept
from restoration.detector.model import DetailNet, damage_loss
from restoration.detector.others import FOLDER as OTHERS_FOLDER
from restoration.detector.others import other_artworks
from restoration.detector.prepare import Prepared, prepare, read_parts, read_prepared, save_parts
from restoration.detector.train import CROP, channels_first
from restoration.device import DEVICE
from restoration.labels import BACKGROUND, CLEAN
from restoration.metrics import paired_bootstrap
from restoration.splits import series_of

STAINS = (6, 10)  # ARTeFACT's classes for dirt and staining
STAIN = 10
FOLDER = Path("outputs/detector/stain_practice")
RUNS_DIR = Path("outputs/detector/runs/stains")
RESULTS_PATH = Path("results/stains.json")
STEPS, BATCH, RATE = 1500, 8, 2e-3
ALLOWED = 0.005  # share of well-kept paint that the cut-off may flag, on 20 paintings kept for it


def draw_stains(image: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, ...]:
    """A copy of the picture (0 to 255) with one to five stains, and masks of where they are.

    The first mask is where a stain clearly shows. The second is where that isn't clear, such as
    brown on black, so those pixels shouldn't count either way. White haze is drawn too but left
    unmarked, because it needs a different repair: the paint is still there underneath.
    """
    height, width = image.shape[:2]
    result = image.astype(np.float32)
    hazy, stained_area = (np.zeros((height, width), bool) for _ in range(2))
    for _ in range(int(rng.integers(1, 6))):
        size = np.exp(rng.uniform(np.log(80), np.log(700)))
        tall = np.exp(rng.uniform(0, 1.5)) if rng.random() < 0.3 else rng.uniform(0.7, 1.4)
        h, w = (int(min(side, n)) for side, n in ((size * tall, height), (size, width)))
        yy, xx = np.mgrid[-1 : 1 : h * 1j, -1 : 1 : w * 1j]
        rough = rng.normal(size=(8, 8)).astype(np.float32)
        rough = cv2.resize(rough, (w, h), interpolation=cv2.INTER_CUBIC)
        inside = 0.75 - np.hypot(yy, xx) + 0.18 * rough  # above 0 inside the stain
        inside[np.maximum(abs(yy), abs(xx)) > 0.97] = -1
        soft = np.clip(inside / rng.uniform(0.03, 0.3), 0, 1)
        cover = soft * rng.uniform(0.35, 1)
        if rng.random() < 0.4:  # water carries dirt outwards, which leaves a darker rim
            rim = np.exp(-(((inside - 0.05) / 0.04) ** 2))
            cover = np.clip(0.4 * cover + 0.6 * rim * (inside > 0), 0, 1)
        top, left = int(rng.integers(0, height - h + 1)), int(rng.integers(0, width - w + 1))
        area = np.s_[top : top + h, left : left + w]
        below = result[area]
        look = rng.random()
        if look < 0.45:  # brown, which darkens blue the most
            strength = rng.uniform(0.25, 0.65)
            stained = below * (1 - strength * np.array([0.55, 0.8, 1.15]) * rng.uniform(0.9, 1.1))
        elif look < 0.6:  # a grey film
            stained = below + (rng.uniform(40, 130) - below) * rng.uniform(0.25, 0.6)
        else:  # a white haze, which damp leaves in old varnish. It is uneven and slightly blue.
            grain = rng.normal(size=(h // 3 + 1, w // 3 + 1)).astype(np.float32)
            grain = cv2.resize(cv2.GaussianBlur(grain, (0, 0), 1.5), (w, h))
            uneven = np.clip(0.8 + 0.35 * rough + 0.6 * grain, 0.1, 1.2)[..., None]
            white = rng.uniform(160, 235) * np.array([0.96, 0.98, 1.03])
            stained = below + (white - below) * rng.uniform(0.5, 1) * uneven
            cover = np.clip(inside / rng.uniform(0.3, 0.8), 0, 1)  # it fades out slowly
        (stained_area if look < 0.6 else hazy)[area] |= cover > 0
        result[area] = below + (stained.clip(0, 255) - below) * cover[..., None]
    result = result.clip(0, 255).round().astype(np.uint8)
    change = np.abs(result.astype(np.int16) - image).mean(axis=2)
    clear = stained_area & ~hazy & (change >= 10)
    return result, clear, stained_area & ~clear & (change >= 2)


def is_test(record: Record) -> bool:
    """The few paintings with dirt or stains are all kept for the test."""
    return record.is_painting and bool(set(record.classes) & set(STAINS))


def prepare_stained(part: int = 0, parts: int = 1) -> None:
    """Every well-kept training painting, plain, and two thirds of them with drawn stains too."""
    numbers = json.loads(LIST_PATH.read_text())["train"]
    model, donors = None, []
    for position, number in list(enumerate(numbers))[part::parts]:
        plain, drawn = (practice_folder(position, number, version) for version in (False, True))
        if plain.exists() and drawn.exists():
            continue
        if model is None:
            model = load_model().to(DEVICE)
            # Never the test paintings, or the model would learn that bits of them have no stain.
            allowed = [r.id for r in read_index() if r.is_painting and not is_test(r)]
            donors = [read_prepared(i) for i in allowed]
        # Two thirds get copied damage, so that missing paint is not mistaken for a stain.
        image, labels = well_kept(number, donors if position % 3 < 2 else [])
        if not plain.exists():
            save_parts(plain, prepare(model, image, labels))
        if not drawn.exists():
            image, marked, faint = draw_stains(image, np.random.default_rng([11, number]))
            labels[marked & (labels == CLEAN)] = STAIN
            labels[faint & (labels == CLEAN)] = BACKGROUND
            save_parts(drawn, prepare(model, image, labels))


def practice_folder(position: int, number: int, drawn: bool) -> Path:
    """A third of the paintings have no version with stains, so there it is the plain one."""
    return FOLDER / (f"{number}-drawn" if drawn and position % 3 != 1 else str(number))


class StainCrops:
    """Random training crops. Half are centred on dirt or a stain."""

    def __init__(self, artworks: list[Prepared], seed: int) -> None:
        self.artworks, self.rng = artworks, np.random.default_rng(seed)
        self.places = []
        for number, artwork in enumerate(artworks):
            rows, cols = artwork.features.shape[:2]
            mask = np.isin(artwork.labels, STAINS)
            patches = mask.reshape(rows, PATCH, cols, PATCH).any(axis=(1, 3))
            if patches.any():
                self.places.append((number, np.argwhere(patches)))

    def crop(self, on_stain: bool) -> tuple[np.ndarray, ...]:
        rng = self.rng
        if on_stain and self.places:
            number, patches = self.places[rng.integers(len(self.places))]
            centre = patches[rng.integers(len(patches))]
        else:
            number = rng.integers(len(self.artworks))
            centre = rng.integers(self.artworks[number].features.shape[:2])
        artwork = self.artworks[number]
        shift = rng.integers(-CROP // 4, CROP // 4 + 1, size=2)
        limit = np.array(artwork.features.shape[:2]) - CROP
        top, left = np.clip(centre - CROP // 2 + shift, 0, limit)
        patches = np.s_[top : top + CROP, left : left + CROP]
        pixels = np.s_[top * PATCH : (top + CROP) * PATCH, left * PATCH : (left + CROP) * PATCH]
        image = artwork.image[pixels].astype(np.float32) / 255
        image = (image - 0.5) * rng.uniform(0.8, 1.2) + 0.5 + rng.uniform(-0.1, 0.1)
        parts = [image, artwork.features[patches].astype(np.float32), artwork.labels[pixels]]
        if rng.random() < 0.5:
            parts = [part[:, ::-1] for part in parts]
        if rng.random() < 0.5:
            parts = [part[::-1] for part in parts]
        image, features, labels = parts
        return (
            channels_first((image - MEAN) / STD),
            channels_first(features),
            np.isin(labels, STAINS)[None].astype(np.float32),
            (labels != BACKGROUND)[None].astype(np.float32),
        )


def fit(sources: list[tuple[StainCrops, int]], steps: int, seed: int) -> DetailNet:
    """Train on batches that take a fixed number of crops from each source."""
    torch.manual_seed(seed)
    model = DetailNet(outputs=1).to(DEVICE, memory_format=torch.channels_last)
    optimiser = torch.optim.AdamW(model.parameters(), RATE, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, RATE, steps)
    started, recent = time.time(), []
    for step in range(1, steps + 1):
        crops = [source.crop(on_stain=n % 2 == 0) for source, size in sources for n in range(size)]
        batch = (torch.from_numpy(np.stack(p)).to(DEVICE) for p in zip(*crops, strict=True))
        image, features, truth, scored = batch
        loss = damage_loss(model(image, features), truth, scored)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()
        recent.append(loss.item())
        if step % 250 == 0 or step == steps:
            passed = time.time() - started
            print(f"  step {step}/{steps}  loss {np.mean(recent):.3f}  {passed:.0f} s", flush=True)
            recent = []
    return model.eval().cpu()


def find_stains(model: DetailNet, artwork: Prepared) -> np.ndarray:
    """The chance, from 0 to 1, that each pixel is dirt or a stain."""
    image = channels_first((artwork.image.astype(np.float32) / 255 - MEAN) / STD)
    parts = (torch.from_numpy(x)[None] for x in (image, channels_first(artwork.features)))
    with torch.inference_mode():
        return model(*parts).sigmoid()[0, 0].numpy()


def ranking(scores: np.ndarray, truth: np.ndarray, bins: int = 1000) -> float:
    """How often a stained pixel scores above an unstained one. 0.5 is a coin toss."""
    hits, rest = (np.histogram(scores[m], bins, (0, 1))[0] for m in (truth, ~truth))
    below = rest.cumsum() - rest
    return float((hits * (below + rest / 2)).sum() / hits.sum() / rest.sum())


def grade(models: list[DetailNet]) -> dict:
    """Test the average of the models on the ten paintings and on the well-kept ones."""

    def score(artwork: Prepared) -> np.ndarray:
        return np.mean([find_stains(model, artwork) for model in models], axis=0)

    numbers = json.loads(LIST_PATH.read_text())
    quiet = np.zeros(1000)
    for number in numbers["choose"]:
        artwork = read_healthy(number, False)
        quiet += np.histogram(score(artwork)[artwork.labels != BACKGROUND], 1000, (0, 1))[0]
    flagged = quiet[::-1].cumsum()[::-1] / quiet.sum()
    cutoff = float(np.flatnonzero(flagged <= ALLOWED)[0]) / 1000 if flagged[-1] <= ALLOWED else 1.0
    paintings = {}
    for record in read_index():
        if not is_test(record):
            continue
        artwork = read_prepared(record.id)
        scores, inside = score(artwork), artwork.labels != BACKGROUND
        truth = np.isin(artwork.labels, STAINS)
        if not truth.any():
            continue
        found = scores >= cutoff
        undamaged = artwork.labels == CLEAN
        paintings[record.id] = {
            "ranking": ranking(scores[inside], truth[inside]),
            "ranking_against_undamaged": ranking(
                scores[truth | undamaged], truth[truth | undamaged]
            ),
            "found": float(found[truth].mean()),
            "undamaged_flagged": float(found[undamaged].mean()),
            "stained_share": float(truth[inside].mean()),
        }
    healthy = []
    for number in numbers["test"]:
        artwork = read_healthy(number, False)
        healthy.append(float((score(artwork)[artwork.labels != BACKGROUND] >= cutoff).mean()))
    result = {"cutoff": cutoff, "paintings": paintings, "well_kept_flagged": healthy}
    names = ("ranking", "ranking_against_undamaged", "found", "undamaged_flagged")
    values = {n: np.array([p[n] for p in paintings.values()]) for n in names}
    # The range shows how much the average depends on which paintings happen to be in the test.
    result["summary"] = {n: _range(v, paintings) for n, v in values.items()}
    result["summary"]["well_kept_flagged"] = float(np.mean(healthy))
    return result


def _range(values: np.ndarray, paintings: dict) -> tuple[float, float, float]:
    return paired_bootstrap(np.zeros(len(values)), values, series=series_of(paintings))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and test the dirt and stain model")
    parser.add_argument("--prepare", action="store_true", help="only draw the stains")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--name", default="real_and_drawn")
    parser.add_argument("--no-drawn", action="store_true", help="well-kept paintings stay clean")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--grade", action="store_true", help="only test the saved models")
    args = parser.parse_args()
    folder = RUNS_DIR / args.name
    if args.prepare:
        prepare_stained(args.part, args.parts)
    elif args.grade:
        models = []
        for path in sorted(folder.glob("seed*.pt")):
            model = DetailNet(outputs=1)
            model.load_state_dict(torch.load(path))
            models.append(model.eval())
        results = json.loads(RESULTS_PATH.read_text()) if RESULTS_PATH.exists() else {}
        results[args.name] = grade(models)
        RESULTS_PATH.write_text(json.dumps(results, indent=1) + "\n")
        print(json.dumps(results[args.name]["summary"], indent=1))
    else:
        numbers = json.loads(LIST_PATH.read_text())["train"]
        folders = [practice_folder(p, n, not args.no_drawn) for p, n in enumerate(numbers)]
        paintings = [read_parts(folder) for folder in folders]
        others = [read_parts(OTHERS_FOLDER / i) for i in other_artworks()]
        model = fit(
            [(StainCrops(others, args.seed), 4), (StainCrops(paintings, args.seed + 1), 4)],
            args.steps,
            args.seed,
        )
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), folder / f"seed{args.seed}.pt")


if __name__ == "__main__":
    main()

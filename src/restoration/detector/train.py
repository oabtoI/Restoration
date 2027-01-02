"""Train the detector and predict damage on paintings it has never seen.

    python -m restoration.detector.train --network detail_net

For each test fold, the next fold is used only to choose the cut-off, and the model trains on the
other three. The test fold plays no part until the end.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from restoration.baselines.evaluate import tally, to_bins
from restoration.baselines.unusualness import MEAN, PATCH, STD
from restoration.data.artefact import read_index
from restoration.detector.fake_specks import add_specks
from restoration.detector.healthy import healthy_for_training
from restoration.detector.model import NETWORKS, OUTPUTS, damage_loss
from restoration.detector.others import others_for_training
from restoration.detector.prepare import (
    CACHE_DIR,
    Prepared,
    full_size_labels,
    prepare_all,
    read_prepared,
)
from restoration.device import DEVICE
from restoration.labels import BACKGROUND, CLEAN, GROUPS, damage_mask, group_mask, group_scored_mask
from restoration.splits import SPLIT_PATH

RUNS_DIR = Path("outputs/detector/runs")
CROP = 18  # patches along one side of a training crop, 252 pixels
BATCH = 8
DUST = 3  # ARTeFACT's class for specks
HEALTHY_SHARE = 3 / 8  # of the training crops, when well-kept paintings are used too
OTHERS_SHARE = 2 / 8  # and when other kinds of artwork are
STEPS = {"patch_head": 1500, "detail_net": 1200}
FINE_TUNE_RATE = 1 / 4  # slower when a model has already been trained
LEARNING_RATE = {"patch_head": 1e-3, "detail_net": 2e-3}


def roles(folds: list[list[str]], test: int) -> tuple[list[str], list[str], list[str]]:
    """Training, cut-off and test paintings when fold `test` is the test set."""
    tune = (test + 1) % len(folds)
    train = [i for n, ids in enumerate(folds) if n not in (test, tune) for i in ids]
    return train, folds[tune], folds[test]


def targets(labels: np.ndarray, only_missing_paint: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """For each output, where the damage is and which pixels count.

    With `only_missing_paint`, the other outputs aren't scored, because the labels don't cover them.
    """
    truth = [damage_mask(labels)] + [group_mask(labels, g) for g in GROUPS]
    grouped = group_scored_mask(labels)
    scored = [labels != BACKGROUND] + [grouped] * len(GROUPS)
    if only_missing_paint:
        scored = [
            s if o == "missing_paint" else s & False for o, s in zip(OUTPUTS, scored, strict=True)
        ]
    return np.stack(truth).astype(np.float32), np.stack(scored).astype(np.float32)


class Crops:
    """Random training crops. Half are centred on damage, of a kind picked at random."""

    def __init__(self, paintings: list[Prepared], seed: int, fake_specks: bool = False) -> None:
        self.fake_specks = fake_specks
        self.paintings = paintings
        self.rng = np.random.default_rng(seed)
        # For every kind of damage, the paintings that have it and the patches where it is.
        self.damaged: dict[str, list[tuple[int, np.ndarray]]] = {g: [] for g in GROUPS}
        for n, painting in enumerate(paintings):
            for group, places in self.damaged.items():
                mask = group_mask(painting.labels, group)
                rows, cols = painting.features.shape[:2]
                patches = mask.reshape(rows, PATCH, cols, PATCH).any(axis=(1, 3))
                if patches.any():
                    places.append((n, np.argwhere(patches)))
        self.kinds = [g for g, places in self.damaged.items() if places]

    def crops(self, size: int) -> list[tuple[np.ndarray, ...]]:
        return [self._crop(on_damage=n % 2 == 0) for n in range(size)]

    def _crop(self, on_damage: bool) -> tuple[np.ndarray, ...]:
        rng = self.rng
        if on_damage and self.kinds:
            places = self.damaged[rng.choice(self.kinds)]
            n, patches = places[rng.integers(len(places))]
            centre = patches[rng.integers(len(patches))]
        else:
            n = rng.integers(len(self.paintings))
            centre = rng.integers(self.paintings[n].features.shape[:2])
        painting = self.paintings[n]
        shift = rng.integers(-CROP // 4, CROP // 4 + 1, size=2)
        limit = np.array(painting.features.shape[:2]) - CROP
        top, left = np.clip(centre - CROP // 2 + shift, 0, limit)
        patches = np.s_[top : top + CROP, left : left + CROP]
        pixels = np.s_[top * PATCH : (top + CROP) * PATCH, left * PATCH : (left + CROP) * PATCH]
        image, labels = painting.image[pixels].astype(np.float32) / 255, painting.labels[pixels]
        if self.fake_specks:
            image, specks = add_specks(image, rng)
            # Real damage keeps its own label, and the area around the artwork is never scored.
            labels = np.where(specks & (labels == CLEAN), DUST, labels)
        image = (image - 0.5) * rng.uniform(0.8, 1.2) + 0.5 + rng.uniform(-0.1, 0.1)
        parts = [image, painting.features[patches].astype(np.float32), labels]
        if rng.random() < 0.5:
            parts = [part[:, ::-1] for part in parts]
        if rng.random() < 0.5:
            parts = [part[::-1] for part in parts]
        image, features, labels = parts
        return (
            channels_first((image - MEAN) / STD),
            channels_first(features),
            *targets(labels, painting.only_missing_paint),
        )


def make_batch(sources: list[tuple[Crops, int]]) -> tuple[torch.Tensor, ...]:
    crops = [crop for source, size in sources for crop in source.crops(size)]
    return tuple(torch.from_numpy(np.stack(part)) for part in zip(*crops, strict=True))


def channels_first(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x.transpose(2, 0, 1), dtype=np.float32)


def fit(
    network: str,
    paintings: list[Prepared],
    steps: int,
    seed: int,
    fake_specks: bool = False,
    healthy: list[Prepared] | None = None,
    others: list[Prepared] | None = None,
    start: Path | None = None,
) -> torch.nn.Module:
    torch.manual_seed(seed)
    # Storing the colours of a pixel side by side is faster on a CPU and changes no result.
    model = NETWORKS[network]().to(DEVICE, memory_format=torch.channels_last)
    if start:
        model.load_state_dict(torch.load(start))
    # The extra sources take their share of each batch, and the damaged paintings get the rest.
    sources = []
    if healthy:
        sources.append((Crops(healthy, seed + 1), round(BATCH * HEALTHY_SHARE)))
    if others:
        sources.append((Crops(others, seed + 2), round(BATCH * OTHERS_SHARE)))
    left = BATCH - sum(size for _, size in sources)
    sources.insert(0, (Crops(paintings, seed, fake_specks), left))
    rate = LEARNING_RATE[network] * (FINE_TUNE_RATE if start else 1)
    optimiser = torch.optim.AdamW(model.parameters(), rate, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, rate, steps)
    started, recent = time.time(), []
    for step in range(1, steps + 1):
        batch = (part.to(DEVICE) for part in make_batch(sources))
        image, features, truth, scored = batch
        image = image.to(memory_format=torch.channels_last)
        loss = damage_loss(model(image, features), truth, scored)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()
        recent.append(loss.item())
        if step % 250 == 0 or step == steps:
            print(
                f"  step {step}/{steps}  loss {np.mean(recent):.3f}  {time.time() - started:.0f} s",
                flush=True,
            )
            recent = []
    return model.eval().cpu()


def predict(model: torch.nn.Module, painting: Prepared) -> dict[str, np.ndarray]:
    """The chance of each kind of damage, from 0 to 1, for every pixel."""
    image = (painting.image.astype(np.float32) / 255 - MEAN) / STD
    device = next(model.parameters()).device
    parts = (torch.from_numpy(channels_first(p))[None] for p in (image, painting.features))
    with torch.inference_mode():
        chance = model(*(p.to(device) for p in parts)).sigmoid()[0].cpu()
    return dict(zip(OUTPUTS, chance.numpy(), strict=True))


def describe_run(folder: Path, network: str, backbone: Path | None) -> None:
    """Keep which network and which DINOv2 a run uses, for whoever opens it later."""
    details = {"network": network, "backbone": backbone.stem if backbone else None}
    path = folder / "run.json"
    if path.exists() and json.loads(path.read_text()) != details:
        raise ValueError(f"{folder} holds another kind of run. Pick another --name")
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(details) + "\n")


def read_run(run: str, network: str | None = None) -> tuple[str, str | None]:
    """The network and DINOv2 of a run. Older runs didn't keep them, so there `network` counts."""
    path = RUNS_DIR / run / "run.json"
    if path.exists():
        details = json.loads(path.read_text())
        return details["network"], details["backbone"]
    return network or (run if run in NETWORKS else "detail_net"), None


def cache_for(backbone: str | None) -> Path:
    """Where the paintings are kept, as seen by this DINOv2."""
    return CACHE_DIR.with_name(f"cache-{backbone}") if backbone else CACHE_DIR


def load_run(run: str, network: str | None = None) -> list[torch.nn.Module]:
    """The trained model of every fold, for pictures that the original DINOv2 has described."""
    network, backbone = read_run(run, network)
    if backbone:
        raise ValueError(
            f"{run} learned from another DINOv2 ({backbone}), so it can't be used here"
        )
    models = []
    for path in sorted((RUNS_DIR / run).glob("fold*.pt")):
        model = NETWORKS[network]()
        model.load_state_dict(torch.load(path))
        models.append(model.eval())
    if not models:
        raise FileNotFoundError(f"there are no trained models in {RUNS_DIR / run}")
    return models


def run_fold(
    network: str,
    fold: int,
    steps: int,
    seed: int,
    folder: Path,
    fake_specks: bool = False,
    use_healthy: bool = False,
    use_others: bool = False,
    cache: Path = CACHE_DIR,
    start: str | None = None,
) -> None:
    """Train one model, then count its scores on the cut-off and test paintings at full size."""
    records = {r.id: r for r in read_index()}
    folds = json.loads(SPLIT_PATH.read_text())["folds"]
    train, tune, test = roles(folds, fold)
    train_folds = [n for n, ids in enumerate(folds) if ids[0] in train]
    healthy = healthy_for_training(train_folds) if use_healthy else None
    others = others_for_training() if use_others else None
    folder.mkdir(parents=True, exist_ok=True)
    print(f"{network}, fold {fold}: training on {len(train)} paintings", flush=True)
    start_path = RUNS_DIR / start / f"fold{fold}.pt" if start else None
    paintings = [read_prepared(i, cache) for i in train]
    model = fit(network, paintings, steps, seed, fake_specks, healthy, others, start_path)
    torch.save(model.state_dict(), folder / f"fold{fold}.pt")
    tables = {}
    for role, ids in (("tune", tune), ("test", test)):
        for painting in ids:
            labels = full_size_labels(records[painting])
            for output, scores in predict(model, read_prepared(painting, cache)).items():
                tables[f"{role}/{painting}/{output}"] = tally(to_bins(scores, labels.shape), labels)
    np.savez_compressed(folder / f"fold{fold}.npz", **tables)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the damage detector")
    parser.add_argument("--network", choices=NETWORKS, default="detail_net")
    parser.add_argument("--folds", type=int, nargs="+", default=range(5))
    parser.add_argument("--steps", type=int, help="training steps, if not the usual number")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fake-specks", action="store_true", help="draw specks while training")
    parser.add_argument(
        "--healthy", action="store_true", help="also learn from well-kept paintings"
    )
    parser.add_argument(
        "--others", action="store_true", help="also learn from damaged frescoes, photos and so on"
    )
    parser.add_argument("--backbone", type=Path, help="weights from restoration.backbone.adapt")
    parser.add_argument("--start", help="carry on from this finished run, more slowly")
    parser.add_argument("--name", help="folder for this run, if not the network's name")
    args = parser.parse_args()
    if args.backbone and (args.healthy or args.others):
        parser.error("the extra artworks are only prepared for the original DINOv2")
    folder = RUNS_DIR / (args.name or args.network)
    describe_run(folder, args.network, args.backbone)
    cache = cache_for(args.backbone.stem if args.backbone else None)
    prepare_all([r for r in read_index() if r.is_painting], cache, args.backbone)
    for fold in args.folds:
        steps = args.steps or STEPS[args.network]
        extras = args.fake_specks, args.healthy, args.others, cache, args.start
        run_fold(args.network, fold, steps, args.seed, folder, *extras)


if __name__ == "__main__":
    main()

"""Unusualness map: finds patches that look unlike the rest of the same painting.

DINOv2 turns each 14-pixel patch into 384 numbers that describe how it looks. A patch whose
nearest matches elsewhere in the painting are still far away is unusual, and may be damaged.

Needs the extra packages: pip install -e ".[model]"
"""

from pathlib import Path

import cv2
import numpy as np

MODEL = "facebook/dinov2-small"
REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"  # pinned so results can be reproduced
PATCH = 14
TILE = 37  # patches along one side of a tile, the size DINOv2 was trained at (518 pixels)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_model(changes: Path | None = None):
    """DINOv2, optionally with the weights that `restoration.backbone.adapt` changed."""
    import torch
    from transformers import AutoModel

    model = AutoModel.from_pretrained(MODEL, revision=REVISION)
    if changes:
        extra = model.load_state_dict(torch.load(changes), strict=False).unexpected_keys
        if extra:
            raise ValueError(f"{changes} doesn't fit this model: {extra}")
    return model.eval()


def patch_features(model, image: np.ndarray, long_side: int) -> np.ndarray:
    """Describe every patch. Returns rows x columns x 384, each description of length 1.

    The painting is resized to `long_side` and read in tiles. Overlapping tiles are averaged.
    """
    import torch

    scale = long_side / max(image.shape[:2])
    rows, cols = (max(TILE, round(side * scale / PATCH)) for side in image.shape[:2])
    how = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(image, (cols * PATCH, rows * PATCH), interpolation=how)
    pixels = (resized.astype(np.float32) / 255 - MEAN) / STD

    total = np.zeros((rows, cols, model.config.hidden_size), dtype=np.float32)
    for top in tile_starts(rows):
        for left in tile_starts(cols):
            tile = pixels[top * PATCH : (top + TILE) * PATCH, left * PATCH : (left + TILE) * PATCH]
            batch = torch.from_numpy(tile.transpose(2, 0, 1).copy())[None]
            with torch.inference_mode():
                tokens = model(pixel_values=batch.to(model.device)).last_hidden_state[0, 1:]
            total[top : top + TILE, left : left + TILE] += (
                tokens.reshape(TILE, TILE, -1).cpu().numpy()
            )
    return total / np.linalg.norm(total, axis=-1, keepdims=True)


def tile_starts(length: int) -> list[int]:
    """Where tiles begin so that they cover `length` patches with as little overlap as possible."""
    count = -(-length // TILE)
    return [int(start) for start in np.linspace(0, length - TILE, count).round()]


def unusual_scores(
    features: np.ndarray, shares: tuple[float, ...], gap: int = 2, chunk: int = 1024
) -> dict[float, np.ndarray]:
    """Average distance from each patch to its most similar patches in the same painting.

    A share of 0.1 compares each patch with the most similar 10%. A small share notices only
    one-off patches. A large share also notices damage that repeats. Patches within `gap` of each
    other are not compared, because neighbours nearly always look alike.
    """
    rows, cols, size = features.shape
    flat = features.reshape(-1, size)
    row, col = np.divmod(np.arange(len(flat)), cols)
    counts = {share: max(1, round(share * len(flat))) for share in shares}
    scores = {share: np.empty(len(flat), dtype=np.float32) for share in shares}
    for start in range(0, len(flat), chunk):
        part = slice(start, start + chunk)
        distance = 1 - flat[part] @ flat.T
        near = (abs(row[part, None] - row) <= gap) & (abs(col[part, None] - col) <= gap)
        distance[near] = np.inf
        nearest = np.partition(distance, sorted({n - 1 for n in counts.values()}), axis=1)
        for share, n in counts.items():
            values = nearest[:, :n]
            usable = np.isfinite(values)
            scores[share][part] = np.where(usable, values, 0).sum(1) / usable.sum(1)
    return {share: values.reshape(rows, cols).clip(0, 1) for share, values in scores.items()}

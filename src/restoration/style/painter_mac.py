"""The same painting model as painter.py, made small enough for a Mac with 8 GB of memory.

It is FLUX.2 [klein] 4B with its weights rounded to 4 bits (Apache 2.0), run by MLX, Apple's own
library. The 8 GB language model isn't needed: one fixed sentence describes every painting, so it
was read ahead of time (`save_words`) and only the result is loaded.

The steps follow the diffusers pipeline that painter.py uses, so that both paint nearly the same
picture from the same seed.
"""

import argparse
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL = {
    "repo_id": "Runpod/FLUX.2-klein-4B-mflux-4bit",
    "allow_patterns": ["transformer/*", "vae/*"],
}
STEPS = 4
MULTIPLE = 16
CACHE = 256 * 2**20  # bytes MLX may keep for reuse. More speeds it up, but crowds a small Mac


def paint_unseen(
    image: np.ndarray, mask: np.ndarray, words: Path, seed: int, model: Path | None = None
) -> np.ndarray:
    """Repaint where `mask` is True, without showing the model what is there now.

    Sides must divide by 16. Expect small changes elsewhere. `words` is a file by `save_words`.
    """
    import mlx.core as mx

    from restoration.style.painter import _seen

    height, width = mask.shape
    if height % MULTIPLE or width % MULTIPLE:
        raise ValueError(f"both sides must divide by {MULTIPLE}")
    rows, columns = height // MULTIPLE, width // MULTIPLE
    transformer, vae = _load(model)
    text = mx.load(str(words))["words"]
    mean = vae.bn.running_mean.astype(mx.float32).reshape(1, -1)
    spread = mx.sqrt(vae.bn.running_var.astype(mx.float32).reshape(1, -1) + vae.bn.eps)

    pixels = mx.array(image.astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)[None]
    start = (_to_patches(vae.encode(pixels).astype(mx.float32)) - mean) / spread
    mx.eval(start)
    noise = mx.array(_noise(rows, columns, seed))
    change = mx.array(_share(mask, rows, columns).reshape(-1, 1))
    kept = mx.array(np.flatnonzero(_seen(mask, rows, columns)))

    places = _places(rows, columns, moment=0)
    shown = _places(rows, columns, moment=10)[kept]
    where = mx.concatenate([places, shown])
    reading = mx.zeros((text.shape[1], 4), mx.int32)
    reading[:, 3] = mx.arange(text.shape[1])

    patches = noise
    amounts = [*noise_amounts(rows * columns), 0.0]
    for now, after in zip(amounts, amounts[1:], strict=False):
        guess = transformer(
            hidden_states=mx.concatenate([patches, start[kept]])[None].astype(text.dtype),
            encoder_hidden_states=text,
            timestep=mx.array([now], mx.float32),
            img_ids=where,
            txt_ids=reading,
        )[0, : rows * columns].astype(mx.float32)
        patches = patches + (after - now) * guess
        outside = (1 - after) * start + after * noise
        patches = (1 - change) * outside + change * patches
        mx.eval(patches)

    latents = _from_patches(patches * spread + mean, rows, columns)
    painted = np.array(vae.decode(latents).astype(mx.float32))[0].transpose(1, 2, 0)
    if not np.isfinite(painted).all() or painted.std() == 0:
        raise RuntimeError("the model returned an empty picture")
    return ((painted + 1) * 127.5).clip(0, 255).round().astype(np.uint8)


def noise_amounts(patches: int) -> list[float]:
    """How much noise is left before each step. Larger pictures keep more of it for longer."""
    many = 0.00016927 * patches + 0.45666666  # for 200 steps
    few = 8.73809524e-05 * patches + 1.89833333  # for 10 steps
    slope = (many - few) / 190
    shift = many if patches > 4300 else slope * STEPS + many - 200 * slope
    even = np.linspace(1, 1 / STEPS, STEPS)
    return [math.exp(shift) / (math.exp(shift) + 1 / amount - 1) for amount in even]


@lru_cache(maxsize=1)
def _load(model: Path | None):
    import mlx.core as mx
    from huggingface_hub import snapshot_download
    from mflux.models.flux2.model.flux2_transformer.transformer import Flux2Transformer
    from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE

    mx.set_cache_limit(CACHE)
    folder = Path(model or snapshot_download(**MODEL))
    transformer, vae = Flux2Transformer(), Flux2VAE()
    vae.decode_mode = Flux2VAE.DECODE_LOW_MEMORY
    for part, name in ((transformer, "transformer"), (vae, "vae")):
        _fill(part, folder / name)
    return transformer, vae


def _fill(part, folder: Path) -> None:
    """Put the saved weights into one part of the model, rounded to 4 bits where they were."""
    import mlx.core as mx
    from mlx import nn

    weights = {}
    for file in sorted(folder.glob("*.safetensors")):
        weights |= mx.load(str(file))
    nn.quantize(part, 64, 4, class_predicate=lambda name, _: f"{name}.scales" in weights)
    part.load_weights(list(weights.items()))


def _to_patches(latents):
    """Every 2 by 2 block of the 32 channels becomes one patch of 128 numbers."""
    _, channels, height, width = latents.shape
    blocks = latents.reshape(channels, height // 2, 2, width // 2, 2)
    return blocks.transpose(1, 3, 0, 2, 4).reshape(-1, channels * 4)


def _from_patches(patches, rows: int, columns: int):
    blocks = patches.reshape(rows, columns, -1, 2, 2).transpose(2, 0, 3, 1, 4)
    return blocks.reshape(1, -1, rows * 2, columns * 2)


def _places(rows: int, columns: int, moment: int):
    """Where each patch belongs. The model tells the start picture from its own by the moment."""
    import mlx.core as mx

    y, x = np.mgrid[:rows, :columns]
    numbers = np.stack([np.full_like(y, moment), y, x, np.zeros_like(y)], axis=-1)
    return mx.array(numbers.reshape(-1, 4).astype(np.int32))


def _noise(rows: int, columns: int, seed: int) -> np.ndarray:
    """The same noise as painter.py, so that a seed means the same picture in both."""
    import torch

    shape, seeded = (1, 128, rows, columns), torch.Generator().manual_seed(seed)
    noise = torch.randn(shape, generator=seeded, dtype=torch.bfloat16)[0].float()
    return noise.numpy().reshape(128, -1).T


def _share(mask: np.ndarray, rows: int, columns: int) -> np.ndarray:
    """How much each patch may change: 0 or 1, and in between along the edge of the mask."""
    import torch

    whole = torch.from_numpy(mask.astype(np.float32))[None, None]
    size = (rows, columns)
    return torch.nn.functional.interpolate(whole, size=size, mode="bilinear")[0, 0].numpy()


def save_words(sentence: str, file: Path) -> None:
    """Read the sentence with the 8 GB language model. Needs a larger computer, but only once."""
    import torch
    from safetensors.torch import save_file

    from restoration.style.painter import _read

    save_file({"words": _read(sentence).to(torch.bfloat16).contiguous()}, str(file))


if __name__ == "__main__":
    from restoration.style.holes import SENTENCE

    parser = argparse.ArgumentParser(description="Save the fixed sentence for painter_mac")
    parser.add_argument("file", type=Path)
    save_words(SENTENCE, parser.parse_args().file)

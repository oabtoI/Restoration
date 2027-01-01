"""The ready-made model that paints: FLUX.2 [klein] 4B, by Black Forest Labs (Apache 2.0).

It looks at the damaged area, a mask, a sentence and a reference picture, and repaints the mask in
four steps. Nobody has trained it on this painting, so what it paints is a believable guess.
"""

import gc
from collections.abc import Iterable
from contextlib import nullcontext
from functools import lru_cache

import numpy as np
import torch
from PIL import Image
from torch.overrides import TorchFunctionMode

MODEL = {
    "pretrained_model_name_or_path": "black-forest-labs/FLUX.2-klein-4B",
    "revision": "e7b7dc27f91deacad38e78976d1f2b499d76a294",
}
STEPS = 4  # the number this version of the model was made for
MULTIPLE = 16  # the model only works on sides that divide by this


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=1)
def _number_type() -> torch.dtype:
    """The model's own number type, or an older one if the GPU can't work with it."""
    try:
        test = torch.ones(1, 4, 8, 8, dtype=torch.bfloat16, device=_device())
        torch.nn.functional.conv2d(test, test[:, :, :3, :3])
        torch.nn.functional.scaled_dot_product_attention(test, test, test)
    except RuntimeError:
        return torch.float16
    return torch.bfloat16


class _RoomyAttention(TorchFunctionMode):
    """Run attention in float32, which older GPUs such as Kaggle's T4 can do without a huge table.

    They have no memory-saving attention for the model's own number type, so a large picture would
    run out of memory. The answer is the same, only slower.
    """

    def __torch_function__(self, function, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if function is not torch.nn.functional.scaled_dot_product_attention:
            return function(*args, **kwargs)
        kind = (args[0] if args else kwargs["query"]).dtype

        def widen(x):
            floating = isinstance(x, torch.Tensor) and x.is_floating_point()
            return x.float() if floating else x

        wide = {name: widen(x) for name, x in kwargs.items()}
        return function(*map(widen, args), **wide).to(kind)


def _attention():
    old = torch.cuda.is_available() and not torch.cuda.is_bf16_supported(including_emulation=False)
    return _RoomyAttention() if old else nullcontext()


def _forget() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


_already_read: dict[str, torch.Tensor] = {}


def read_ahead(sentences: Iterable[str]) -> None:
    """Turn sentences into numbers, then drop the 8 GB language model that did it.

    Reading many at once saves time, because that model is loaded from disk only once.
    """
    new = [s for s in dict.fromkeys(sentences) if s not in _already_read]
    if not new:
        return
    from diffusers import Flux2KleinInpaintPipeline

    _painter.cache_clear()  # both big models together don't fit in 16 GB
    _forget()
    reader = Flux2KleinInpaintPipeline.from_pretrained(
        **MODEL, transformer=None, vae=None, torch_dtype=_number_type()
    ).to(_device())
    with torch.no_grad():
        for sentence in new:
            _already_read[sentence] = reader.encode_prompt(prompt=sentence)[0].cpu()
    del reader
    _forget()


def _read(sentence: str) -> torch.Tensor:
    read_ahead([sentence])
    return _already_read[sentence]


@lru_cache(maxsize=1)
def _painter():
    from diffusers import Flux2KleinInpaintPipeline

    painter = Flux2KleinInpaintPipeline.from_pretrained(
        **MODEL, text_encoder=None, tokenizer=None, torch_dtype=_number_type()
    ).to(_device())
    painter.set_progress_bar_config(disable=True)
    return painter


def paint(
    image: np.ndarray, mask: np.ndarray, sentence: str, reference: np.ndarray | None, seed: int
) -> np.ndarray:
    """Repaint where `mask` is True. Sides must divide by 16. Expect small changes elsewhere."""
    height, width = mask.shape
    if height % MULTIPLE or width % MULTIPLE:
        raise ValueError(f"both sides must divide by {MULTIPLE}")
    numbers = _read(sentence).to(_device())
    for scale in (1, 0.75, 0.5):
        size = tuple(max(1, round(n * scale / MULTIPLE)) * MULTIPLE for n in (width, height))
        try:
            painted = _run(image, mask, numbers, reference, seed, size)
            break
        except torch.OutOfMemoryError:
            if scale == 0.5:
                raise
            print(f"Not enough GPU memory at {size}, trying a smaller picture", flush=True)
        _forget()  # outside the except, which would keep the failed attempt in memory
    if painted.std() == 0:
        raise RuntimeError("the model returned an empty picture")
    return painted


def paint_unseen(
    image: np.ndarray, mask: np.ndarray, sentence: str, reference: np.ndarray | None, seed: int
) -> np.ndarray:
    """Like `paint`, but the model isn't shown what is inside the mask.

    It usually sees the whole picture, and copies whatever is in the hole: bare canvas, or the
    blur of an earlier fill. Without it, the model has to work out what belongs there.
    """
    painter = _painter_for(sentence)
    usual = painter.prepare_image_latents

    def without_the_hole(*args, **kwargs):
        patches, places = usual(*args, **kwargs)
        rows, columns = (int(places[0, :, axis].max()) + 1 for axis in (1, 2))
        if reference is not None:  # the first patches belong to the picture, at its first moment
            own = places[0][places[0, :, 0] == places[0, 0, 0]]
            rows, columns = (int(own[:, axis].max()) + 1 for axis in (1, 2))
        kept = np.ones(patches.shape[1], bool)
        kept[: rows * columns] = _seen(mask, rows, columns).ravel()
        kept = torch.from_numpy(kept).to(patches.device)
        return patches[:, kept], places[:, kept]

    painter.prepare_image_latents = without_the_hole
    try:
        return paint(image, mask, sentence, reference, seed)
    finally:
        del painter.prepare_image_latents


def _seen(mask: np.ndarray, rows: int, columns: int) -> np.ndarray:
    """Which patches of the picture are at least half real paint."""
    share = Image.fromarray(mask.astype(np.float32)).resize((columns, rows), Image.Resampling.BOX)
    seen = np.asarray(share) <= 0.5
    return seen if seen.any() else np.ones_like(seen)


def _painter_for(sentence: str):
    _read(sentence)  # first, because reading a new sentence drops the painter
    return _painter()


def _run(image, mask, numbers, reference, seed, size) -> np.ndarray:
    full = image.shape[1::-1]
    with _attention():
        result = _painter()(
            prompt_embeds=numbers,
            image=Image.fromarray(image).resize(size, Image.Resampling.LANCZOS),
            mask_image=Image.fromarray(mask.astype(np.uint8) * 255).resize(size, 0),
            image_reference=None if reference is None else Image.fromarray(reference),
            strength=1.0,
            num_inference_steps=STEPS,
            guidance_scale=1.0,
            generator=torch.Generator().manual_seed(seed),
        ).images[0]
    return np.asarray(result.resize(full, Image.Resampling.LANCZOS))

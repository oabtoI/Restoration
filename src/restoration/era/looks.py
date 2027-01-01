"""Describe how a whole painting looks, as a list of numbers that can be compared.

Two ready-made models are compared, and neither has been trained further here:
- `dino`: DINOv2-small, which the app already uses. It mostly sees what is in a picture.
- `csd`: Contrastive Style Descriptors (Somepalli and others, 2024, MIT), made to see style and to
  ignore what is in the picture. A 2.4 GB download.
"""

from argparse import Namespace
from collections.abc import Callable
from functools import lru_cache

import cv2
import numpy as np

from restoration.baselines.unusualness import MEAN, STD, load_model

CSD = {
    "repo_id": "tomg-group-umd/CSD-ViT-L",
    "filename": "pytorch_model.bin",
    "revision": "5bc26a6fb0487f3f00a2a7313135103a005b1b67",
}
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
Look = Callable[[np.ndarray], np.ndarray]


def middle_square(image: np.ndarray, side: int) -> np.ndarray:
    """The middle of the picture, `side` pixels wide, as CSD was trained on."""
    height, width = image.shape[:2]
    short = min(height, width)
    top, left = (height - short) // 2, (width - short) // 2
    square = image[top : top + short, left : left + short]
    way = cv2.INTER_AREA if short > side else cv2.INTER_CUBIC
    return cv2.resize(square, (side, side), interpolation=way)


def _batch(image: np.ndarray, mean: np.ndarray, std: np.ndarray):
    import torch

    pixels = (middle_square(image, 224).astype(np.float32) / 255 - mean) / std
    return torch.from_numpy(pixels.transpose(2, 0, 1).copy())[None]


@lru_cache(maxsize=1)
def _dino():
    return load_model()


def dino(image: np.ndarray) -> np.ndarray:
    import torch

    with torch.inference_mode():
        found = _dino()(pixel_values=_batch(image, MEAN, STD)).last_hidden_state[0, 0]
    return _length_one(found.numpy())


@lru_cache(maxsize=1)
def _csd():
    """CSD's picture reader and the table that turns its answer into a style.

    Its file uses the names of OpenAI's CLIP code. They are translated here, so that the package
    with that code isn't needed.
    """
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import CLIPVisionConfig, CLIPVisionModel

    # The file also holds its training settings. They are plain values, which the safe loader must
    # be told to expect. It still refuses anything that could run code.
    plain = [(np._core.multiarray.scalar, "numpy.core.multiarray.scalar"), np.dtype, Namespace]
    plain += [type(np.dtype(kind)) for kind in ("float64", "float32", "int64")]
    with torch.serialization.safe_globals(plain):
        saved = torch.load(hf_hub_download(**CSD), map_location="cpu", weights_only=True, mmap=True)
    saved = saved.get("model_state_dict", saved)
    saved = {name.removeprefix("module."): value for name, value in saved.items()}
    config = CLIPVisionConfig(
        hidden_size=1024,
        intermediate_size=4096,
        num_hidden_layers=24,
        num_attention_heads=16,
        patch_size=14,
        image_size=224,
        hidden_act="quick_gelu",
    )
    model = CLIPVisionModel(config)
    wanted = model.state_dict()
    prefix = "vision_model." if any(n.startswith("vision_model.") for n in wanted) else ""
    renamed = {prefix + name: value.float() for name, value in rename(saved).items()}
    model.load_state_dict(renamed, strict=False)
    missing = set(wanted) - set(renamed) - {f"{prefix}embeddings.position_ids"}
    if missing or set(renamed) - set(wanted):
        raise ValueError(f"CSD's file doesn't fit: {sorted(missing)[:3]}")
    return model.eval(), saved["last_layer_style"].float()


def rename(saved: dict) -> dict:
    """OpenAI's names for the parts of CLIP's picture reader, as the names transformers uses."""
    plain = {
        "class_embedding": "embeddings.class_embedding",
        "positional_embedding": "embeddings.position_embedding.weight",
        "conv1.weight": "embeddings.patch_embedding.weight",
        "ln_pre": "pre_layrnorm",
        "ln_post": "post_layernorm",
        "ln_1": "layer_norm1",
        "ln_2": "layer_norm2",
        "mlp.c_fc": "mlp.fc1",
        "mlp.c_proj": "mlp.fc2",
        "attn.out_proj": "self_attn.out_proj",
        "transformer.resblocks": "encoder.layers",
    }
    result = {}
    for name, value in saved.items():
        if not name.startswith("backbone.") or name == "backbone.proj":
            continue
        name = name.removeprefix("backbone.")
        for old, new in plain.items():
            name = name.replace(old, new)
        if "attn.in_proj_" in name:  # one table for three jobs
            start, kind = name.split("attn.in_proj_")
            for job, part in zip("qkv", value.chunk(3), strict=True):
                result[f"{start}self_attn.{job}_proj.{kind}"] = part
        else:
            result[name] = value
    return result


def csd(image: np.ndarray) -> np.ndarray:
    import torch

    model, style = _csd()
    with torch.inference_mode():
        found = model(pixel_values=_batch(image, CLIP_MEAN, CLIP_STD)).pooler_output[0]
    return _length_one((found @ style).numpy())


def _length_one(numbers: np.ndarray) -> np.ndarray:
    return (numbers / np.linalg.norm(numbers)).astype(np.float32)


LOOKS: dict[str, Look] = {"dino": dino, "csd": csd}

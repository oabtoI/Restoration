import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from restoration.style import painter  # noqa: E402


class FakePipeline:
    """Runs out of memory on pictures wider than `limit`."""

    def __init__(self, limit):
        self.limit, self.sizes = limit, []

    def __call__(self, prompt_embeds, image, mask_image, **_):
        assert image.size == mask_image.size and image.width % 16 == 0 and image.height % 16 == 0
        assert prompt_embeds.device.type == painter._device()
        self.sizes.append(image.size)
        if image.width > self.limit:
            raise torch.OutOfMemoryError("full")
        return type("Result", (), {"images": [image]})


@pytest.fixture
def picture():
    return np.random.default_rng(0).integers(0, 256, (160, 320, 3)).astype(np.uint8)


def use(monkeypatch, pipeline):
    monkeypatch.setattr(painter, "_read", lambda sentence: torch.ones(1, 4, 8))
    monkeypatch.setattr(painter, "_painter", lambda: pipeline)


def test_a_full_gpu_gets_a_smaller_picture(monkeypatch, picture):
    pipeline = FakePipeline(limit=240)
    use(monkeypatch, pipeline)
    result = painter.paint(picture, np.ones((160, 320), bool), "hair", None, 0)
    assert result.shape == picture.shape
    assert [width for width, _ in pipeline.sizes] == [320, 240]


def test_it_gives_up_when_nothing_fits(monkeypatch, picture):
    use(monkeypatch, FakePipeline(limit=0))
    with pytest.raises(torch.OutOfMemoryError):
        painter.paint(picture, np.ones((160, 320), bool), "hair", None, 0)


def test_roomy_attention_gives_the_same_answer():
    q, k, v = (torch.randn(1, 2, 50, 16, dtype=torch.bfloat16) for _ in range(3))
    attend = torch.nn.functional.scaled_dot_product_attention
    seen = []

    class Spy(painter.TorchFunctionMode):
        def __torch_function__(self, function, types, args=(), kwargs=None):
            if function is attend:
                seen.append((args[0] if args else kwargs["query"]).dtype)
            return function(*args, **(kwargs or {}))

    plain = attend(q, k, v)
    with Spy(), painter._RoomyAttention():
        roomy = attend(query=q, key=k, value=v, attn_mask=None)
    assert seen == [torch.float32] and roomy.dtype == torch.bfloat16
    assert torch.allclose(plain, roomy, atol=0.05)


def test_the_model_is_only_shown_patches_with_real_paint():
    mask = np.zeros((64, 96), bool)
    mask[16:48, 32:64] = True
    seen = painter._seen(mask, 4, 6)
    assert not seen[1:3, 2:4].any()
    assert seen.sum() == 24 - 4
    assert painter._seen(np.ones((64, 96), bool), 4, 6).all()  # nothing left to go by


def test_sentences_are_read_with_the_language_model_loaded_once(monkeypatch):
    diffusers = types.ModuleType("diffusers")
    loads = []

    class Reader:
        @classmethod
        def from_pretrained(cls, **_):
            loads.append(1)
            return cls()

        def to(self, device):
            return self

        def encode_prompt(self, prompt):
            return (torch.full((1, 2), float(len(prompt))),)

    diffusers.Flux2KleinInpaintPipeline = Reader
    monkeypatch.setitem(sys.modules, "diffusers", diffusers)
    monkeypatch.setattr(painter, "_already_read", {})
    painter.read_ahead(["a", "bb", "a"])
    assert painter._read("bb")[0, 0] == 2 and len(loads) == 1
    painter._read("ccc")
    assert len(loads) == 2

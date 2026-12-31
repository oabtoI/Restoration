"""Two small networks that turn DINOv2 features into a damage map.

`PatchHead` sees only the features, one per 14-pixel patch, so its map is blurry. `DetailNet` also
looks at the full-detail picture, because a crack is thinner than a patch.
"""

import torch
from torch import nn
from torch.nn import functional as F

from restoration.labels import GROUPS

OUTPUTS = ("any_damage", *GROUPS)
FEATURES = 768


class PatchHead(nn.Module):
    """One weight for each feature and output, the simplest head there is."""

    def __init__(self) -> None:
        super().__init__()
        self.dropout = nn.Dropout2d(0.2)
        self.head = nn.Conv2d(FEATURES, len(OUTPUTS), kernel_size=1)

    def forward(self, image: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        return _resize(self.head(self.dropout(features)), image)


class DetailNet(nn.Module):
    """Shrinks the picture in steps, mixes in the DINOv2 features, then builds the map back up.

    Each 2 x 2 block of pixels is stacked into one position first. Nothing is lost, and training
    is several times faster on a computer without a GPU.
    """

    def __init__(self, width: int = 24, outputs: int = len(OUTPUTS)) -> None:
        super().__init__()
        self.look_fine = _block(3 * 4, width)
        self.look_middle = _block(width, 2 * width)
        self.look_wide = _block(2 * width, 4 * width)
        self.dropout = nn.Dropout2d(0.2)
        self.shrink_features = nn.Conv2d(FEATURES, 4 * width, kernel_size=1)
        self.mix = _block(8 * width, 4 * width)
        self.build_middle = _block(6 * width, 2 * width)
        self.build_fine = _block(3 * width, width)
        self.head = nn.Conv2d(width, outputs, kernel_size=1)

    def forward(self, image: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        fine = self.look_fine(F.pixel_unshuffle(image, 2))
        middle = self.look_middle(F.max_pool2d(fine, 2, ceil_mode=True))
        wide = self.look_wide(F.max_pool2d(middle, 2, ceil_mode=True))
        context = _resize(self.shrink_features(self.dropout(features)), wide)
        x = self.mix(torch.cat([wide, context], dim=1))
        x = self.build_middle(torch.cat([middle, _resize(x, middle)], dim=1))
        x = self.build_fine(torch.cat([fine, _resize(x, fine)], dim=1))
        return _resize(self.head(x), image)


NETWORKS = {"patch_head": PatchHead, "detail_net": DetailNet}


def damage_loss(logits: torch.Tensor, truth: torch.Tensor, scored: torch.Tensor) -> torch.Tensor:
    """Pixel-by-pixel error plus Dice, which keeps rare damage from being ignored."""
    pixel = F.binary_cross_entropy_with_logits(logits, truth, reduction="none")
    pixel = (pixel * scored).sum() / scored.sum().clamp(min=1)
    predicted, truth = logits.sigmoid() * scored, truth * scored
    each = (0, 2, 3)  # one Dice score for each output, over the whole batch
    overlap = 2 * (predicted * truth).sum(each) + 1
    dice = 1 - overlap / (predicted.sum(each) + truth.sum(each) + 1)
    return pixel + dice.mean()


def _block(inputs: int, outputs: int) -> nn.Sequential:
    layers = []
    for size in (inputs, outputs):
        layers += [
            nn.Conv2d(size, outputs, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, outputs),
            nn.ReLU(inplace=True),
        ]
    return nn.Sequential(*layers)


def _resize(x: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    return F.interpolate(x, size=like.shape[-2:], mode="bilinear", align_corners=False)

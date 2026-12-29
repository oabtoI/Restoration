"""Use a GPU if there is one."""

import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

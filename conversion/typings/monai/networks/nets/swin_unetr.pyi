"""MONAI 1.6 patch-merging base used by the swin_unetr recipe."""

import torch

class PatchMergingV2(torch.nn.Module):
    norm: torch.nn.Module
    reduction: torch.nn.Module
    def __init__(
        self, dim: int, norm_layer: type[torch.nn.LayerNorm] = ..., spatial_dims: int = 3,
    ) -> None: ...

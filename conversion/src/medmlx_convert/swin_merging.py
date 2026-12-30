"""SwinUNETR patch merging as MONAI released it before 1.5."""

import torch
from monai.networks.nets.swin_unetr import PatchMergingV2

# Two phases repeat, so (1, 1, 0) and (0, 1, 1) are never sampled.
LEGACY_PHASES = (
    (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1),
    (1, 0, 1), (0, 1, 0), (0, 0, 1), (1, 1, 1),
)


class LegacyPatchMerging(PatchMergingV2):
    """MONAI 1.4.0 ``PatchMerging`` for ``(batch, depth, height, width, channels)``.

    MONAI 1.5.0 changed the layer to sample all eight 2x2x2 phases. Weights released
    for the earlier layer load without error but segment differently in the new one.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Pad odd dimensions, concatenate the legacy phases, normalize and reduce."""
        _, d, h, w, _ = x.shape
        x = torch.nn.functional.pad(x, (0, 0, 0, w % 2, 0, h % 2, 0, d % 2))
        merged = torch.cat([x[:, i::2, j::2, k::2, :] for i, j, k in LEGACY_PHASES], -1)
        return self.reduction(self.norm(merged))

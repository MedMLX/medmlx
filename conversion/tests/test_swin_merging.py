"""The SwinUNETR export must keep the patch merging its released weights expect."""

import torch

from medmlx_convert.swin_merging import LegacyPatchMerging


def test_legacy_merging_repeats_two_phases_and_pads_odd_dimensions() -> None:
    merging = LegacyPatchMerging(1)
    merging.add_module("norm", torch.nn.Identity())
    merging.add_module("reduction", torch.nn.Identity())
    # Each voxel holds its own (depth, height, width) index as 4d + 2h + w.
    block = torch.arange(8.0).reshape(1, 2, 2, 2, 1)
    assert merging(block).flatten().tolist() == [0, 4, 2, 1, 5, 2, 1, 7]
    assert merging(torch.ones(1, 3, 2, 1, 1)).shape == (1, 2, 1, 1, 8)

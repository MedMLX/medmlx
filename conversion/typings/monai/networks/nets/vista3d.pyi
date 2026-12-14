"""MONAI 1.6 VISTA-3D network factory used by the vista3d recipe."""

import torch

class VISTA3D(torch.nn.Module):
    image_encoder: torch.nn.Module
    class_head: torch.nn.Module
    point_head: torch.nn.Module

def vista3d132(encoder_embed_dim: int = 48, in_channels: int = 1) -> VISTA3D: ...

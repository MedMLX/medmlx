# Derived from MedSAM2 and SAM 2. Copyright Meta Platforms, Inc. and affiliates.
# Licensed under the Apache License, Version 2.0.
"""Non-overlapping square attention windows on channels-last MLX feature maps."""

from __future__ import annotations

import mlx.core as mx


def window_partition(x: mx.array, window_size: int) -> tuple[mx.array, tuple[int, int]]:
    """Zero-pad (B, H, W, C) to whole windows and split into (B * nW, ws, ws, C)."""
    b, h, w, c = x.shape
    pad_h = (window_size - h % window_size) % window_size
    pad_w = (window_size - w % window_size) % window_size
    if pad_h or pad_w:
        x = mx.pad(x, [(0, 0), (0, pad_h), (0, pad_w), (0, 0)])
    hp, wp = h + pad_h, w + pad_w
    x = mx.reshape(x, (b, hp // window_size, window_size, wp // window_size, window_size, c))
    windows = mx.reshape(mx.transpose(x, (0, 1, 3, 2, 4, 5)), (-1, window_size, window_size, c))
    return windows, (hp, wp)


def window_unpartition(
    windows: mx.array, window_size: int, pad_hw: tuple[int, int], hw: tuple[int, int]
) -> mx.array:
    """Inverse of ``window_partition``: merge windows and crop the padding back to ``hw``."""
    hp, wp = pad_hw
    h, w = hw
    b = windows.shape[0] // (hp * wp // window_size // window_size)
    x = mx.reshape(windows, (b, hp // window_size, wp // window_size, window_size, window_size, -1))
    x = mx.reshape(mx.transpose(x, (0, 1, 3, 2, 4, 5)), (b, hp, wp, -1))
    return x[:, :h, :w, :] if hp > h or wp > w else x

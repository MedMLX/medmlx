"""Parity tests for shared Winograd F(6, 3) 2D convolutions."""

from __future__ import annotations

import mlx.core as mlx
import numpy as np
import pytest

from medmlx_core.runtime import import_mlx
from medmlx_core.winograd import uses_winograd, winograd_conv2d


@pytest.mark.parametrize("dtype_name", ["float32", "float16"])
def test_winograd_conv2d_equals_mx_conv2d_exactly_when_mlx_uses_winograd(
    dtype_name: str,
) -> None:
    mx = import_mlx()
    dtype = mx.float32 if dtype_name == "float32" else mx.float16
    rng = np.random.default_rng(7)
    w = mx.array(rng.normal(scale=0.1, size=(128, 3, 3, 128)).astype(np.float32)).astype(dtype)
    conv = winograd_conv2d(mx)
    prepared = conv.prepare(w)

    def matches_mx_conv2d(height: int) -> bool:
        x = mx.array(
            rng.normal(scale=0.1, size=(1, height, 64, 128)).astype(np.float32)
        ).astype(dtype)
        actual = conv(x, prepared)
        expected = mx.conv2d(x, w, padding=1)
        mx.eval(actual, expected)
        # Widening float16 to float32 is exact, so this compares the bits.
        return np.array_equal(
            np.array(actual, dtype=np.float32), np.array(expected, dtype=np.float32)
        )

    with mlx.config.scoped_update(MLX_CONV_WINOGRAD=1):
        assert uses_winograd(1, 64, 64, 128, 128)
        assert matches_mx_conv2d(64)
        for c_in, c_out in ((64, 64), (48, 256), (128, 144)):
            assert not uses_winograd(1, 64, 64, c_in, c_out)
        # One row fewer falls below MLX's 4096-pixel threshold.
        assert not uses_winograd(1, 63, 64, 128, 128)
        assert not matches_mx_conv2d(63)
    with mlx.config.scoped_update(MLX_CONV_WINOGRAD=0):
        assert not uses_winograd(1, 64, 64, 128, 128)
        assert not matches_mx_conv2d(64)

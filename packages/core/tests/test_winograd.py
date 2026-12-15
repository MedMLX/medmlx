"""Parity tests for shared Winograd F(6, 3) 2D convolutions."""

from __future__ import annotations

import numpy as np
import pytest

from medmlx_core.runtime import import_mlx
from medmlx_core.winograd import uses_winograd, winograd_conv2d


def test_uses_winograd_matches_mlx_thresholds() -> None:
    assert uses_winograd(1, 64, 64, 128, 128) is True
    assert uses_winograd(1, 32, 32, 128, 128) is False
    assert uses_winograd(1, 64, 64, 64, 64) is False
    assert uses_winograd(1, 64, 64, 48, 256) is False
    assert uses_winograd(1, 64, 64, 128, 144) is False


@pytest.mark.parametrize("dtype_name", ["float32", "float16"])
def test_winograd_conv2d_matches_mx_conv2d(dtype_name: str) -> None:
    mx = import_mlx()
    dtype = mx.float32 if dtype_name == "float32" else mx.float16
    rng = np.random.default_rng(7)
    x = mx.array(rng.normal(scale=0.1, size=(1, 64, 64, 128)).astype(np.float32)).astype(dtype)
    w = mx.array(rng.normal(scale=0.1, size=(128, 3, 3, 128)).astype(np.float32)).astype(dtype)

    conv = winograd_conv2d(mx)
    prepared = conv.prepare(w)
    actual = conv(x, prepared)
    expected = mx.conv2d(x, w, padding=1)
    mx.eval(actual, expected)

    np.testing.assert_allclose(
        np.array(actual, dtype=np.float32),
        np.array(expected, dtype=np.float32),
        atol=1e-5,
        rtol=1e-5,
    )

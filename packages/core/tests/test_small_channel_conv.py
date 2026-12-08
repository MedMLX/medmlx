"""Tests for ``medmlx_core.small_channel_conv`` across 1..4 input channels and both layouts."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from medmlx_core.runtime import import_mlx
from medmlx_core.small_channel_conv import small_channel_conv3d, small_channel_conv3d_eligible

if TYPE_CHECKING:
    from medmlx_core.small_channel_conv import ConvLayout
    from medmlx_core.typing import MlxRuntime


@pytest.mark.parametrize("layout", ["ndhwc", "ncdhw"])
@pytest.mark.parametrize("out_channels", [16, 24, 32, 48])
def test_single_channel_conv3d_matches_mlx_bitwise(
    layout: ConvLayout, out_channels: int
) -> None:
    mx = cast("MlxRuntime", import_mlx())
    rng = np.random.default_rng(100 + out_channels)
    x_nc = rng.standard_normal((2, 1, 9, 11, 13)).astype(np.float32)
    w_nc = rng.standard_normal((out_channels, 1, 3, 3, 3)).astype(np.float32)

    x_nh_mx = mx.array(np.moveaxis(x_nc, 1, -1))
    w_nh_mx = mx.array(np.moveaxis(w_nc, 1, -1))
    expected = mx.conv3d(x_nh_mx, w_nh_mx, padding=1)
    mx.eval(expected)

    x_in = x_nh_mx if layout == "ndhwc" else mx.array(x_nc)
    w_in = w_nh_mx if layout == "ndhwc" else mx.array(w_nc)
    assert small_channel_conv3d_eligible(x_in, w_in, layout=layout)
    actual = small_channel_conv3d(x_in, w_in, layout=layout, mx=mx)
    mx.eval(actual)

    actual_host = np.asarray(actual, dtype=np.float32)
    if layout == "ncdhw":
        actual_host = np.moveaxis(actual_host, 1, -1)
    np.testing.assert_array_equal(actual_host, np.asarray(expected, dtype=np.float32))


@pytest.mark.parametrize("layout", ["ndhwc", "ncdhw"])
@pytest.mark.parametrize("in_channels", [1, 2, 3, 4])
@pytest.mark.parametrize("with_bias", [False, True])
def test_small_channel_conv3d_matches_float64(
    layout: ConvLayout, in_channels: int, with_bias: bool
) -> None:
    mx = cast("MlxRuntime", import_mlx())
    rng = np.random.default_rng(200 + in_channels)
    out_channels = 24
    x_nc = rng.standard_normal((2, in_channels, 7, 9, 11)).astype(np.float32)
    w_nc = (
        rng.standard_normal((out_channels, in_channels, 3, 3, 3))
        / np.sqrt(27 * in_channels)
    ).astype(np.float32)
    bias = rng.standard_normal(out_channels).astype(np.float32) if with_bias else None

    x_in = mx.array(x_nc if layout == "ncdhw" else np.moveaxis(x_nc, 1, -1))
    w_in = mx.array(w_nc if layout == "ncdhw" else np.moveaxis(w_nc, 1, -1))
    b_in = mx.array(bias) if bias is not None else None
    assert small_channel_conv3d_eligible(x_in, w_in, layout=layout)
    actual = small_channel_conv3d(x_in, w_in, b_in, layout=layout, mx=mx)
    mx.eval(actual)

    padded = np.pad(x_nc.astype(np.float64), [(0, 0), (0, 0), (1, 1), (1, 1), (1, 1)])
    expected = np.zeros((2, out_channels, 7, 9, 11), dtype=np.float64)
    w64 = w_nc.astype(np.float64)
    for kd in range(3):
        for kh in range(3):
            for kw in range(3):
                expected += np.einsum(
                    "bcdhw,oc->bodhw",
                    padded[:, :, kd : kd + 7, kh : kh + 9, kw : kw + 11],
                    w64[:, :, kd, kh, kw],
                )
    if bias is not None:
        expected += bias.astype(np.float64)[None, :, None, None, None]

    host = np.asarray(actual, dtype=np.float64)
    if layout == "ndhwc":
        host = np.moveaxis(host, -1, 1)
    np.testing.assert_allclose(host, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("layout", ["ndhwc", "ncdhw"])
@pytest.mark.parametrize("in_channels", [1, 3])
def test_small_channel_conv3d_batch_invariant(layout: ConvLayout, in_channels: int) -> None:
    mx = cast("MlxRuntime", import_mlx())
    rng = np.random.default_rng(300 + in_channels)
    x_nc = rng.standard_normal((4, in_channels, 5, 6, 7)).astype(np.float32)
    w_nc = rng.standard_normal((16, in_channels, 3, 3, 3)).astype(np.float32)
    x_mx = mx.array(x_nc if layout == "ncdhw" else np.moveaxis(x_nc, 1, -1))
    w_mx = mx.array(w_nc if layout == "ncdhw" else np.moveaxis(w_nc, 1, -1))

    y4 = small_channel_conv3d(x_mx, w_mx, layout=layout, mx=mx)
    y2 = small_channel_conv3d(x_mx[:2], w_mx, layout=layout, mx=mx)
    y1 = small_channel_conv3d(x_mx[3:4], w_mx, layout=layout, mx=mx)
    mx.eval(y4, y2, y1)
    h4 = np.asarray(y4, dtype=np.float32)
    np.testing.assert_array_equal(np.asarray(y2, dtype=np.float32), h4[:2])
    np.testing.assert_array_equal(np.asarray(y1, dtype=np.float32), h4[3:4])

"""Parity tests for native NDHWC instance normalization and fused epilogue kernels."""

from __future__ import annotations

from typing import cast

import mlx.core as mx
import numpy as np
import pytest

from medmlx_core.instance_norm import (
    dual_instance_norm_add_act_ndhwc,
    group_norm_affine_ndhwc,
    instance_norm_affine_ndhwc,
    instance_norm_ndhwc,
)
from medmlx_core.nax_conv import nax_available, nax_conv3d, pack_weight
from medmlx_core.typing import MlxRuntime

_MX = cast(MlxRuntime, mx)


def _ref_in_np(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    x64 = x.astype(np.float64)
    mean = x64.mean(axis=(1, 2, 3), keepdims=True)
    var = x64.var(axis=(1, 2, 3), keepdims=True)
    return ((x64 - mean) / np.sqrt(var + eps)).astype(np.float32)


def _lrelu_np(x: np.ndarray, slope: float = 0.01) -> np.ndarray:
    return np.where(x >= 0.0, x, x * slope).astype(np.float32)


def _host_f32(arr: mx.array) -> np.ndarray:
    return np.asarray(arr, dtype=np.float32)


@pytest.mark.parametrize(
    ("channels", "batch", "dtype", "slope"),
    [
        (1, 1, mx.float32, None),
        (14, 4, mx.float32, 0.01),
        (24, 1, mx.float16, 0.01),
        (32, 4, mx.float32, None),
        (32, 1, mx.float16, None),
        (48, 4, mx.float16, 0.01),
        (64, 1, mx.float32, 0.01),
        (96, 4, mx.float16, None),
    ],
)
def test_instance_norm_ndhwc_matches_reference(
    channels: int,
    batch: int,
    dtype: mx.Dtype,
    slope: float | None,
) -> None:
    rng = np.random.default_rng(100 + channels + batch)
    raw = (rng.normal(2.5, 1.5, size=(batch, 12, 16, 14, channels))).astype(
        np.float16 if dtype == mx.float16 else np.float32
    )
    x = mx.array(raw)
    out = instance_norm_ndhwc(x, eps=1e-5, leaky_slope=slope, out_dtype=mx.float32, mx=_MX)
    _MX.eval(out)
    expected = _ref_in_np(raw, eps=1e-5)
    if slope is not None:
        expected = _lrelu_np(expected, slope)
    atol = 2e-3 if dtype == mx.float16 else 5e-6
    rtol = 2e-3 if dtype == mx.float16 else 1e-5
    np.testing.assert_allclose(_host_f32(out), expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize("normalize_x", [True, False])
@pytest.mark.parametrize("dtype", [mx.float32, mx.float16])
def test_dual_instance_norm_add_act_ndhwc(normalize_x: bool, dtype: mx.Dtype) -> None:
    rng = np.random.default_rng(42 if normalize_x else 7)
    y_np = rng.normal(-0.5, 1.8, size=(2, 16, 18, 12, 48)).astype(
        np.float16 if dtype == mx.float16 else np.float32
    )
    x_np = rng.normal(1.2, 0.9, size=(2, 16, 18, 12, 48)).astype(
        np.float16 if dtype == mx.float16 else np.float32
    )
    out = dual_instance_norm_add_act_ndhwc(
        mx.array(y_np),
        mx.array(x_np),
        normalize_x=normalize_x,
        eps=1e-5,
        leaky_slope=0.01,
        out_dtype=dtype,
        mx=_MX,
    )
    _MX.eval(out)
    ref_x = _ref_in_np(x_np, eps=1e-5) if normalize_x else x_np.astype(np.float32)
    expected = _lrelu_np(_ref_in_np(y_np, eps=1e-5) + ref_x, 0.01)
    atol = 3e-3 if dtype == mx.float16 else 1e-5
    rtol = 3e-3 if dtype == mx.float16 else 1e-5
    np.testing.assert_allclose(_host_f32(out.astype(mx.float32)), expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", [mx.float32, mx.float16])
def test_instance_norm_affine_fused_into_nax_conv3d(dtype: mx.Dtype) -> None:
    if not nax_available(_MX):
        pytest.skip("NAX unavailable")
    rng = np.random.default_rng(77)
    x_np = rng.normal(0.5, 1.3, size=(1, 16, 16, 16, 32)).astype(
        np.float16 if dtype == mx.float16 else np.float32
    )
    w_np = (rng.normal(0.0, 0.05, size=(32, 3, 3, 3, 32))).astype(
        np.float16 if dtype == mx.float16 else np.float32
    )
    b_np = np.zeros((32,), dtype=np.float16 if dtype == mx.float16 else np.float32)
    x = mx.array(x_np)
    w = mx.array(w_np)
    b = mx.array(b_np)
    packed = pack_weight(w, _MX, layout="ndhwc")

    aff = instance_norm_affine_ndhwc(x, eps=1e-5, mx=_MX)
    fused = nax_conv3d(
        x,
        packed,
        b,
        layout="ndhwc",
        affine=aff,
        activation="leaky_relu",
        leaky_slope=0.01,
        mx=_MX,
    )
    unfused_in = instance_norm_ndhwc(x, eps=1e-5, leaky_slope=0.01, out_dtype=dtype, mx=_MX)
    unfused = nax_conv3d(unfused_in, packed, b, layout="ndhwc", mx=_MX)
    _MX.eval(fused, unfused)
    atol = 5e-3 if dtype == mx.float16 else 5e-6
    np.testing.assert_allclose(
        _host_f32(fused.astype(mx.float32)),
        _host_f32(unfused.astype(mx.float32)),
        rtol=atol,
        atol=atol,
    )


@pytest.mark.parametrize("channels", [32, 64])
@pytest.mark.parametrize("dtype", [mx.float32, mx.float16])
def test_group_norm_affine_ndhwc_matches_reference(
    channels: int, dtype: mx.Dtype
) -> None:
    batch = 2
    groups = 32
    rng = np.random.default_rng(500 + batch + channels)
    x_np = rng.normal(1.2, 1.5, size=(batch, 8, 8, 8, channels)).astype(
        np.float16 if dtype == mx.float16 else np.float32
    )
    w_np = rng.normal(1.0, 0.25, size=(channels,)).astype(np.float32)
    b_np = rng.normal(0.0, 0.25, size=(channels,)).astype(np.float32)

    affine = group_norm_affine_ndhwc(
        mx.array(x_np), mx.array(w_np), mx.array(b_np), groups=groups, eps=1e-5, mx=_MX
    )
    _MX.eval(affine)
    aff_np = np.asarray(affine, dtype=np.float32).reshape(batch, channels, 2)
    actual = x_np.astype(np.float32) * aff_np[:, None, None, None, :, 0] + aff_np[
        :, None, None, None, :, 1
    ]

    x64 = x_np.astype(np.float64).reshape(batch, 8 * 8 * 8, groups, channels // groups)
    mean = x64.mean(axis=(1, 3), keepdims=True)
    var = x64.var(axis=(1, 3), keepdims=True)
    normed = ((x64 - mean) / np.sqrt(var + 1e-5)).reshape(batch, 8, 8, 8, channels)
    expected = (normed * w_np.astype(np.float64) + b_np.astype(np.float64)).astype(np.float32)

    atol = 3e-3 if dtype == mx.float16 else 5e-6
    np.testing.assert_allclose(actual, expected, rtol=atol, atol=atol)


@pytest.mark.parametrize("groups", [None, 4])
def test_outlying_first_voxel_keeps_statistics_precise(groups: int | None) -> None:
    # Padded scan corners sit tens of standard deviations from the channel mean.
    channels = 32
    x_np = np.random.default_rng(9).normal(0.0, 1.0, size=(2, 32, 32, 32, channels))
    x_np = x_np.astype(np.float32)
    x_np[:, 0, 0, 0] = 150.0
    x = mx.array(x_np)
    if groups is None:
        affine = instance_norm_affine_ndhwc(x, eps=1e-5, mx=_MX)
    else:
        affine = group_norm_affine_ndhwc(
            x, mx.ones((channels,)), mx.zeros((channels,)), groups=groups, eps=1e-5, mx=_MX
        )
    size = channels // (groups or channels)
    grouped = x_np.astype(np.float64).reshape(2, -1, channels // size, size)
    expected = np.repeat(1.0 / np.sqrt(grouped.var(axis=(1, 3)) + 1e-5), size, axis=1)
    actual = _host_f32(affine).reshape(2, channels, 2)[..., 0]
    np.testing.assert_allclose(actual, expected, rtol=2e-6)

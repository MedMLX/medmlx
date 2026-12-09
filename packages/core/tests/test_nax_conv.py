"""Tests for ``medmlx_core.nax_conv`` across NCDHW/NDHWC, FP32/FP16, fusions and slabs."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from numpy.typing import NDArray

from medmlx_core.group_norm import group_norm_affine
from medmlx_core.nax_conv import (
    PackedWeightCache,
    nax_available,
    nax_conv3d,
    nax_conv3d_beneficial,
    nax_eligible,
    pack_upsample_weight,
    pack_weight,
)
from medmlx_core.nax_dual_conv import nax_dual_conv3d
from medmlx_core.runtime import import_mlx

if TYPE_CHECKING:
    from medmlx_core.nax_conv import ConvLayout, PackActivation
    from medmlx_core.typing import MlxRuntime

type Float64Array = NDArray[np.float64]

_RELATIVE_FP32 = 2e-6


def _conv_reference(x: Float64Array, w: Float64Array, stride: tuple[int, int, int]) -> Float64Array:
    batch, _, d, h, width = x.shape
    padded = np.pad(x, [(0, 0), (0, 0), (1, 1), (1, 1), (1, 1)])
    out_shape = [(n - 1) // s + 1 for n, s in zip((d, h, width), stride, strict=True)]
    out = np.zeros((batch, w.shape[0], *out_shape))
    for kd in range(3):
        for kh in range(3):
            for kw in range(3):
                window = padded[
                    :,
                    :,
                    kd : kd + stride[0] * out_shape[0] : stride[0],
                    kh : kh + stride[1] * out_shape[1] : stride[1],
                    kw : kw + stride[2] * out_shape[2] : stride[2],
                ]
                out += np.einsum("bcdhw,oc->bodhw", window, w[:, :, kd, kh, kw])
    return out


def _group_norm_act(
    x: Float64Array,
    weight: Float64Array,
    bias: Float64Array,
    groups: int,
    activation: PackActivation,
    leaky_slope: float = 0.01,
) -> Float64Array:
    grouped = x.reshape(x.shape[0], groups, -1)
    mean = grouped.mean(-1, keepdims=True)
    var = grouped.var(-1, keepdims=True)
    y = ((grouped - mean) / np.sqrt(var + 1e-6)).reshape(x.shape)
    y = y * weight[None, :, None, None, None] + bias[None, :, None, None, None]
    if activation == "silu":
        return y / (1.0 + np.exp(-y))
    if activation == "relu":
        return np.maximum(y, 0.0)
    if activation == "leaky_relu":
        return np.where(y >= 0.0, y, y * leaky_slope)
    return y


@pytest.mark.parametrize("layout", ["ncdhw", "ndhwc"])
@pytest.mark.parametrize(
    ("shape", "out_channels", "stride"),
    [
        ((2, 64, 8, 16, 16), 64, (1, 1, 1)),
        ((2, 512, 4, 8, 8), 512, (1, 1, 1)),
        ((1, 48, 8, 12, 12), 48, (1, 1, 1)),
        ((1, 96, 8, 12, 12), 96, (1, 1, 1)),
        ((1, 256, 6, 4, 4), 256, (1, 1, 1)),
        ((1, 4, 8, 8, 8), 4, (1, 1, 1)),
        ((1, 32, 8, 12, 16), 64, (2, 2, 2)),
        ((1, 32, 8, 12, 16), 48, (1, 2, 2)),
    ],
)
def test_nax_conv3d_fp32_matches_float64(
    layout: ConvLayout,
    shape: tuple[int, int, int, int, int],
    out_channels: int,
    stride: tuple[int, int, int],
) -> None:
    mx = cast("MlxRuntime", import_mlx())
    if not nax_available(mx):
        pytest.skip("NAX convolution requires an M5-class GPU on macOS 26.2+")
    rng = np.random.default_rng(13 + out_channels)
    x_nc = rng.standard_normal(shape).astype(np.float32)
    w_nc = (
        rng.standard_normal((out_channels, shape[1], 3, 3, 3)) / np.sqrt(27 * shape[1])
    ).astype(np.float32)
    b = rng.standard_normal(out_channels).astype(np.float32)

    x_in = mx.array(x_nc if layout == "ncdhw" else np.moveaxis(x_nc, 1, -1))
    w_in = mx.array(w_nc if layout == "ncdhw" else np.moveaxis(w_nc, 1, -1))
    assert nax_eligible(w_in, layout=layout)
    packed = pack_weight(w_in, mx, layout=layout)
    y = nax_conv3d(x_in, packed, mx.array(b), layout=layout, stride=stride, mx=mx)
    mx.eval(y)

    host = np.asarray(y, dtype=np.float64)
    if layout == "ndhwc":
        host = np.moveaxis(host, -1, 1)
    expected = _conv_reference(x_nc.astype(np.float64), w_nc.astype(np.float64), stride)
    expected += b[None, :, None, None, None]
    assert host.shape == expected.shape
    assert np.isfinite(host).all()
    np.testing.assert_allclose(host, expected, rtol=0, atol=_RELATIVE_FP32 * np.abs(expected).max())


@pytest.mark.parametrize("layout", ["ncdhw", "ndhwc"])
def test_nax_conv3d_fp16_matches_float64(layout: ConvLayout) -> None:
    mx = cast("MlxRuntime", import_mlx())
    if not nax_available(mx):
        pytest.skip("NAX convolution requires an M5-class GPU on macOS 26.2+")
    rng = np.random.default_rng(29)
    x_nc = rng.standard_normal((1, 48, 8, 8, 8)).astype(np.float16)
    w_nc = (rng.standard_normal((48, 48, 3, 3, 3)) / np.sqrt(27 * 48)).astype(np.float16)
    b = rng.standard_normal(48).astype(np.float16)

    x_in = mx.array(x_nc if layout == "ncdhw" else np.moveaxis(x_nc, 1, -1))
    w_in = mx.array(w_nc if layout == "ncdhw" else np.moveaxis(w_nc, 1, -1))
    packed = pack_weight(w_in, mx, layout=layout)
    y = nax_conv3d(x_in, packed, mx.array(b), layout=layout, mx=mx)
    mx.eval(y)
    assert y.dtype == mx.float16

    host = np.asarray(y, dtype=np.float64)
    if layout == "ndhwc":
        host = np.moveaxis(host, -1, 1)
    expected = _conv_reference(x_nc.astype(np.float64), w_nc.astype(np.float64), (1, 1, 1))
    expected += b.astype(np.float64)[None, :, None, None, None]
    np.testing.assert_allclose(host, expected, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("layout", ["ncdhw", "ndhwc"])
@pytest.mark.parametrize("activation", ["none", "silu", "relu", "leaky_relu"])
def test_nax_conv3d_fused_norm_activation_and_residual(
    layout: ConvLayout, activation: PackActivation
) -> None:
    mx = cast("MlxRuntime", import_mlx())
    if not nax_available(mx):
        pytest.skip("NAX convolution requires an M5-class GPU on macOS 26.2+")
    rng = np.random.default_rng(7)
    batch, channels, out_channels, groups = 2, 64, 48, 8
    x_nc = (2 * rng.standard_normal((batch, channels, 4, 8, 8)) + 0.5).astype(np.float32)
    w_nc = (
        rng.standard_normal((out_channels, channels, 3, 3, 3)) / np.sqrt(27 * channels)
    ).astype(np.float32)
    batch_bias = rng.standard_normal((batch, out_channels)).astype(np.float32)
    norm_w = (1 + 0.1 * rng.standard_normal(channels)).astype(np.float32)
    norm_b = (0.1 * rng.standard_normal(channels)).astype(np.float32)
    res_nc = rng.standard_normal((batch, out_channels, 4, 8, 8)).astype(np.float32)

    x_nc_mx = mx.array(x_nc)
    affine = group_norm_affine(
        x_nc_mx, mx.array(norm_w), mx.array(norm_b), groups=groups, eps=1e-6, mx=mx
    )
    x_in = x_nc_mx if layout == "ncdhw" else mx.array(np.moveaxis(x_nc, 1, -1))
    w_in = mx.array(w_nc if layout == "ncdhw" else np.moveaxis(w_nc, 1, -1))
    res_in = mx.array(res_nc if layout == "ncdhw" else np.moveaxis(res_nc, 1, -1))
    packed = pack_weight(w_in, mx, layout=layout)

    y = nax_conv3d(
        x_in,
        packed,
        mx.array(batch_bias),
        layout=layout,
        affine=affine,
        activation=activation,
        leaky_slope=0.01,
        output_scale=0.5,
        residual=res_in,
        mx=mx,
    )
    mx.eval(y)

    host = np.asarray(y, dtype=np.float64)
    if layout == "ndhwc":
        host = np.moveaxis(host, -1, 1)
    prepared = _group_norm_act(
        x_nc.astype(np.float64),
        norm_w.astype(np.float64),
        norm_b.astype(np.float64),
        groups,
        activation,
    )
    expected = (
        _conv_reference(prepared, w_nc.astype(np.float64), (1, 1, 1))
        + batch_bias[:, :, None, None, None]
    ) * 0.5 + res_nc.astype(np.float64)
    np.testing.assert_allclose(host, expected, rtol=0, atol=_RELATIVE_FP32 * np.abs(expected).max())


@pytest.mark.parametrize("layout", ["ncdhw", "ndhwc"])
def test_nax_conv3d_upsample_and_depth_slabs(
    layout: ConvLayout, monkeypatch: pytest.MonkeyPatch
) -> None:
    mx = cast("MlxRuntime", import_mlx())
    if not nax_available(mx):
        pytest.skip("NAX convolution requires an M5-class GPU on macOS 26.2+")
    import medmlx_core.nax_conv as nax_mod

    rng = np.random.default_rng(17)
    x_nc = rng.standard_normal((1, 32, 9, 6, 8)).astype(np.float32)
    w_nc = (rng.standard_normal((32, 32, 3, 3, 3)) / np.sqrt(27 * 32)).astype(np.float32)
    b = rng.standard_normal(32).astype(np.float32)

    x_in = mx.array(x_nc if layout == "ncdhw" else np.moveaxis(x_nc, 1, -1))
    w_in = mx.array(w_nc if layout == "ncdhw" else np.moveaxis(w_nc, 1, -1))
    cache = PackedWeightCache()
    packed = cache.get(w_in, layout=layout, mx=mx)
    assert cache.get(w_in, layout=layout, mx=mx) is packed

    whole = np.asarray(
        nax_conv3d(x_in, packed, mx.array(b), layout=layout, mx=mx), dtype=np.float32
    )
    plane = (6 + 2) * (8 + 2) * 32 * 4
    monkeypatch.setattr(nax_mod, "_SLAB_PACK_BYTES", 4 * plane)
    slabbed = np.asarray(
        nax_conv3d(x_in, packed, mx.array(b), layout=layout, mx=mx), dtype=np.float32
    )
    np.testing.assert_array_equal(slabbed, whole)

    # Upsampling fold
    x_up = rng.standard_normal((1, 32, 4, 4, 4)).astype(np.float32)
    x_up_in = mx.array(x_up if layout == "ncdhw" else np.moveaxis(x_up, 1, -1))
    packed_up = pack_upsample_weight(w_in, mx, layout=layout)
    y_up = np.asarray(
        nax_conv3d(x_up_in, packed_up, mx.array(b), layout=layout, upsample=True, mx=mx),
        dtype=np.float64,
    )
    if layout == "ndhwc":
        y_up = np.moveaxis(y_up, -1, 1)
    expected_up = _conv_reference(
        x_up.astype(np.float64).repeat(2, 2).repeat(2, 3).repeat(2, 4),
        w_nc.astype(np.float64),
        (1, 1, 1),
    ) + b[None, :, None, None, None]
    np.testing.assert_allclose(
        y_up, expected_up, rtol=0, atol=_RELATIVE_FP32 * np.abs(expected_up).max()
    )


def test_nax_helpers_and_disable_env(monkeypatch: pytest.MonkeyPatch) -> None:
    mx = cast("MlxRuntime", import_mlx())
    monkeypatch.setenv("MEDMLX_NAX_CONV", "0")
    assert not nax_available(mx)
    monkeypatch.delenv("MEDMLX_NAX_CONV", raising=False)
    monkeypatch.setenv("CUSTOM_NAX_OFF", "0")
    assert not nax_available(mx, disable_env="CUSTOM_NAX_OFF")
    assert not nax_conv3d_beneficial((128, 128, 128), 1, 32)
    assert nax_conv3d_beneficial((96, 96, 96), 3, 32)
    assert not nax_conv3d_beneficial((64, 64, 64), 96, 192, stride=2)
    assert nax_conv3d_beneficial((64, 64, 64), 96, 192, stride=2, fused=True)
    assert nax_conv3d_beneficial((16, 16, 16), 320, 320)
    assert not nax_conv3d_beneficial((16, 16, 16), 320, 320, dtype_bits=16)


@pytest.mark.parametrize("layout", ["ncdhw", "ndhwc"])
@pytest.mark.parametrize("dtype_name", ["float32", "float16"])
def test_nax_conv3d_batch_invariant_and_fp16_cache(layout: ConvLayout, dtype_name: str) -> None:
    mx = cast("MlxRuntime", import_mlx())
    if not nax_available(mx):
        pytest.skip("NAX convolution requires an M5-class GPU on macOS 26.2+")

    rng = np.random.default_rng(41)
    dtype = mx.float16 if dtype_name == "float16" else mx.float32
    np_dtype = np.float16 if dtype_name == "float16" else np.float32
    cache = PackedWeightCache()

    # Exercise both split==1 (32->32) and split>1 (256->256) plus upsample=True across B=4,2,1.
    for in_ch, out_ch, spatial, upsample in [
        (32, 32, (4, 6, 6), False),
        (256, 256, (2, 4, 4), False),
        (32, 32, (3, 4, 4), True),
    ]:
        w_nc = (
            rng.standard_normal((out_ch, in_ch, 3, 3, 3)) / np.sqrt(27 * in_ch)
        ).astype(np.float32)
        b = rng.standard_normal(out_ch).astype(np.float32)
        w_mx = mx.array(w_nc if layout == "ncdhw" else np.moveaxis(w_nc, 1, -1))
        b_mx = mx.array(b.astype(np_dtype))

        packed = cache.get(w_mx, layout=layout, upsample=upsample, dtype=dtype, mx=mx)
        assert packed.dtype == mx.float16
        assert cache.get(w_mx, layout=layout, upsample=upsample, dtype=dtype, mx=mx) is packed

        outputs: list[NDArray[np.float32]] = []
        for batch in (4, 2, 1):
            x_nc = rng.standard_normal((batch, in_ch, *spatial)).astype(np.float32)
            x_host = (x_nc if layout == "ncdhw" else np.moveaxis(x_nc, 1, -1)).astype(np_dtype)
            x_mx = mx.array(x_host)
            y = nax_conv3d(x_mx, packed, b_mx, layout=layout, upsample=upsample, mx=mx)
            mx.eval(y)
            outputs.append(np.asarray(y, dtype=np.float32))

        x4 = rng.standard_normal((4, in_ch, *spatial)).astype(np.float32)
        x4_mx = mx.array((x4 if layout == "ncdhw" else np.moveaxis(x4, 1, -1)).astype(np_dtype))
        y4 = np.asarray(
            nax_conv3d(x4_mx, packed, b_mx, layout=layout, upsample=upsample, mx=mx),
            dtype=np.float64,
        )
        y2 = np.asarray(
            nax_conv3d(x4_mx[:2], packed, b_mx, layout=layout, upsample=upsample, mx=mx),
            dtype=np.float64,
        )
        y1 = np.asarray(
            nax_conv3d(x4_mx[3:4], packed, b_mx, layout=layout, upsample=upsample, mx=mx),
            dtype=np.float64,
        )
        tol = 5e-3 if dtype_name == "float16" else 2e-5
        np.testing.assert_allclose(y2, y4[:2], rtol=0, atol=tol)
        np.testing.assert_allclose(y1, y4[3:4], rtol=0, atol=tol)
        assert outputs[-1].shape[0] == 1


@pytest.mark.parametrize("compute_fp16", [False, True])
def test_dual_decoder_preserves_separate_convolution_rounding(compute_fp16: bool) -> None:
    """Cover independent rounded contributions, borders, partial tiles and batch offsets."""
    mx = cast("MlxRuntime", import_mlx())
    if not nax_available(mx):
        pytest.skip("M5 NAX required")
    rng = np.random.default_rng(920)
    dtype = mx.float16 if compute_fp16 else mx.float32
    inputs = [mx.array(rng.standard_normal((2, 9, 7, 5, 32), dtype=np.float32)) for _ in range(2)]
    filters = [
        pack_weight(
            mx.array(rng.standard_normal((64, 3, 3, 3, 32), dtype=np.float32)).astype(dtype),
            mx, layout="ndhwc",
        )
        for _ in inputs
    ]
    zero = mx.zeros((64,), dtype=dtype)
    expected = [
        nax_conv3d(x.astype(dtype), w, zero, layout="ndhwc", mx=mx).astype(mx.float32)
        for x, w in zip(inputs, filters, strict=True)
    ]
    actual = nax_dual_conv3d(
        inputs[0], inputs[1], filters[0], filters[1], compute_fp16=compute_fp16, mx=mx,
    )
    np.testing.assert_array_equal(
        np.asarray(actual, dtype=np.float32),
        np.asarray(expected[0] + expected[1], dtype=np.float32),
    )

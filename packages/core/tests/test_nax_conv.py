"""Tests for ``medmlx_core.nax_conv`` across NCDHW/NDHWC, FP32/FP16, fusions and slabs."""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING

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
    try_nax_conv3d,
)
from medmlx_core.nax_dual_conv import (
    NaxActivation,
    nax_add_projected_skip,
    nax_conv3d_with_sums,
    nax_dual_conv3d,
    nax_skip_and_downsample,
)
from medmlx_core.runtime import import_mlx, supports_nax, tf32_active

if TYPE_CHECKING:
    from mlx.core import array

    from medmlx_core.nax_conv import ConvLayout, PackActivation

type Float64Array = NDArray[np.float64]

_RELATIVE_FP32 = 2e-6


def test_discarding_cache_releases_packed_weight_while_source_is_live() -> None:
    mx = import_mlx()
    source = mx.ones((32, 32, 3, 3, 3), dtype=mx.float32)
    cache = PackedWeightCache()
    packed = cache.get(source, mx=mx)
    mx.eval(packed)
    reference = weakref.ref(packed)
    del packed, cache
    assert reference() is None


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
    mx = import_mlx()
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
    mx = import_mlx()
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
    mx = import_mlx()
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
    mx = import_mlx()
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
    mx = import_mlx()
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


@pytest.mark.parametrize("weight_layout", ["ncdhw", "ndhwc"])
@pytest.mark.parametrize("dtype_name", ["float16", "float32"])
def test_try_nax_conv3d_packs_and_runs_the_same_kernel(
    dtype_name: str, weight_layout: ConvLayout
) -> None:
    mx = import_mlx()
    if not nax_available(mx):
        pytest.skip("NAX convolution requires an M5-class GPU on macOS 26.2+")
    dtype = mx.float16 if dtype_name == "float16" else mx.float32
    rng = np.random.default_rng(5)
    x = mx.array(rng.standard_normal((1, 8, 12, 16, 32)).astype(np.float32)).astype(dtype)
    filters = (rng.standard_normal((48, 3, 3, 3, 32)) / np.sqrt(27 * 32)).astype(np.float32)
    ndhwc = mx.array(filters)
    weight = ndhwc if weight_layout == "ndhwc" else mx.transpose(ndhwc, (0, 4, 1, 2, 3))
    cache = PackedWeightCache()
    packed = pack_weight(ndhwc.astype(dtype), mx, layout="ndhwc")
    for bias in (None, mx.array(rng.standard_normal(48).astype(np.float32))):
        actual = try_nax_conv3d(
            x, weight, bias, cache=cache, layout="ndhwc", weight_layout=weight_layout,
            single_slab=True, mx=mx,
        )
        expected = nax_conv3d(
            x, packed, mx.zeros((48,)) if bias is None else bias, layout="ndhwc", mx=mx
        )
        assert actual is not None and actual.dtype == dtype
        assert bool(mx.all(actual == expected))


def test_try_nax_conv3d_leaves_unsuited_layers_to_mlx(monkeypatch: pytest.MonkeyPatch) -> None:
    mx = import_mlx()
    cache = PackedWeightCache()
    x = mx.zeros((1, 8, 8, 8, 32))
    weight = mx.zeros((32, 3, 3, 3, 32))

    def runs(x: array, weight: array, *, stride: int = 1, fused: bool = False) -> bool:
        result = try_nax_conv3d(
            x, weight, cache=cache, layout="ndhwc", stride=stride, fused=fused, mx=mx
        )
        return result is not None

    assert runs(x, weight) is nax_available(mx)
    assert runs(x, weight, stride=2, fused=True) is nax_available(mx)
    assert not runs(x, weight, stride=2)
    assert not runs(x, mx.zeros((32, 1, 1, 1, 32)))
    assert not runs(x[..., :1], weight[..., :1])
    assert not runs(x.astype(mx.bfloat16), weight)
    wide = mx.zeros((1, 32, 2, 2, 1024))
    assert try_nax_conv3d(wide, mx.zeros((32, 32, 3, 3, 3)), cache=cache, mx=mx) is None
    monkeypatch.setenv("MEDMLX_NAX_CONV", "0")
    assert not runs(x, weight)


def test_nax_kernels_raise_before_m5() -> None:
    """Earlier GPUs compile the NAX tiles with another fragment layout and return wrong values."""
    mx = import_mlx()
    if supports_nax(mx):
        pytest.skip("runs only on GPUs without NAX")
    x = mx.zeros((1, 6, 6, 32, 32), dtype=mx.float32)
    packed = pack_weight(mx.zeros((32, 3, 3, 3, 32), dtype=mx.float32), mx, layout="ndhwc")
    bias = mx.zeros((32,), dtype=mx.float32)
    with pytest.raises(RuntimeError, match="neural accelerators"):
        nax_conv3d(x, packed, bias, layout="ndhwc", mx=mx)
    with pytest.raises(RuntimeError, match="neural accelerators"):
        nax_dual_conv3d(x, x, packed, packed, compute_fp16=False, mx=mx)


@pytest.mark.parametrize("layout", ["ncdhw", "ndhwc"])
@pytest.mark.parametrize("dtype_name", ["float32", "float16"])
def test_nax_conv3d_batch_invariant_and_fp16_cache(layout: ConvLayout, dtype_name: str) -> None:
    mx = import_mlx()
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


@pytest.mark.parametrize(("batch", "width", "channels"), [(4, 8, 320), (2, 24, 256)])
def test_independent_nax_views_keep_single_sample_tap_order(
    batch: int, width: int, channels: int,
) -> None:
    """Cross the reduction split thresholds of the liver and pancreas bottlenecks."""
    mx = import_mlx()
    if not nax_available(mx):
        pytest.skip("M5 NAX required")
    rng = np.random.default_rng(37)
    x = mx.array(rng.standard_normal((batch, width, width, width, channels), dtype=np.float32))
    weight = mx.array(rng.standard_normal((channels, 3, 3, 3, channels), dtype=np.float32))
    packed = pack_weight(weight, mx, layout="ndhwc")
    bias = mx.array(rng.standard_normal(channels, dtype=np.float32))
    actual = nax_conv3d(x, packed, bias, layout="ndhwc", match_single=True, mx=mx)
    for i in range(batch):
        expected = nax_conv3d(x[i:i + 1], packed, bias, layout="ndhwc", mx=mx)
        np.testing.assert_array_equal(
            np.asarray(actual[i:i + 1], dtype=np.float32).view(np.uint32),
            np.asarray(expected, dtype=np.float32).view(np.uint32),
        )


@pytest.mark.parametrize(
    ("shape", "outputs", "activate"),
    [
        ((2, 24, 17, 31, 64), 24, False),
        ((2, 24, 17, 31, 64), 48, False),
        ((2, 24, 20, 32, 64), 24, False),
        ((2, 24, 18, 32, 64), 48, False),
        ((2, 24, 19, 23, 80), 48, False),
        ((2, 48, 19, 23, 80), 48, False),
        ((2, 4, 17, 21, 112), 32, False),
        ((2, 32, 17, 21, 112), 32, False),
        ((1, 32, 128, 160, 112), 32, False),
        ((1, 4, 17, 31, 64), 32, False),
        ((2, 32, 17, 31, 64), 32, False),
        ((2, 64, 17, 31, 64), 64, False),
        ((2, 48, 17, 31, 64), 48, False),
        ((2, 64, 17, 31, 64), 32, False),
        ((2, 96, 17, 31, 64), 48, False),
        ((2, 128, 17, 31, 64), 64, False),
        ((2, 32, 33, 33, 32), 32, True),
        ((2, 48, 33, 33, 32), 48, True),
        ((1, 32, 96, 96, 96), 32, True),
        ((2, 48, 96, 96, 96), 48, True),
        ((1, 128, 32, 32, 32), 128, False),
        ((1, 256, 20, 36, 36), 256, False),
        ((1, 320, 4, 4, 4), 320, False),
    ],
)
def test_channels_last_convolution_matches_packed_layout(
    shape: tuple[int, int, int, int, int], outputs: int, activate: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check decoder tiles, per-sample affine, partial rows and nonzero bias."""
    mx = import_mlx()
    if not nax_available(mx):
        pytest.skip("M5 NAX required")
    rng = np.random.default_rng(572)
    channels = shape[1]
    if shape[2:] == (96, 96, 96):
        # Identical rows with different per-sample affines except at two
        # stripe boundaries. The last channel must invalidate the whole halo.
        row = rng.standard_normal((1, channels, 1, 1, 96), dtype=np.float32)
        values = np.broadcast_to(row, shape).copy()
        values[0, -1, 16, 15, 32] += 2
        values[-1, -1, 79, 80, 63] -= 3
    elif channels == 24 and shape[3:] == (32, 64):
        # The partial depth block and each sample have distinct reference
        # rows. A one-voxel change across a stripe must invalidate its halo.
        rows = rng.standard_normal((shape[0], channels, 2, 1, 64), dtype=np.float32)
        values = np.broadcast_to(rows.repeat(16, axis=2)[:, :, :shape[2]], shape).copy()
        values[0, -1, 16, 15, 32] += 2
        values[1, -1, 15, 16, 31] -= 3
    else:
        values = rng.standard_normal(shape, dtype=np.float32)
    weight = rng.standard_normal((outputs, channels, 3, 3, 3), dtype=np.float32)
    packed = pack_weight(mx.array(weight), mx)
    bias = mx.array(rng.standard_normal(outputs, dtype=np.float32))
    affine = (
        mx.array(rng.standard_normal(shape[0] * channels * 2, dtype=np.float32))
        if activate else None
    )
    activation: PackActivation = "leaky_relu" if activate else "none"
    expected = nax_conv3d(
        mx.array(values), packed, bias, affine=affine, activation=activation,
        leaky_slope=0.13, mx=mx,
    )
    if channels == 256:
        # Exercise the head's four-plane tail and its halo against a single slab.
        import medmlx_core.nax_conv as nax_mod

        monkeypatch.setattr(nax_mod, "_SLAB_PACK_BYTES", 28 * 1024**2)
    actual = nax_conv3d(
        mx.array(np.moveaxis(values, 1, -1)), packed, bias, layout="ndhwc",
        affine=affine, activation=activation, leaky_slope=0.13, mx=mx,
    )
    np.testing.assert_array_equal(
        np.asarray(actual, dtype=np.float32).view(np.uint32),
        np.moveaxis(np.asarray(expected, dtype=np.float32), 1, -1).view(np.uint32),
    )


@pytest.mark.parametrize("compute_fp16", [False, True])
@pytest.mark.parametrize("width", [5, 32, 64])
def test_dual_decoder_preserves_separate_convolution_rounding(
    compute_fp16: bool, width: int,
) -> None:
    """Cover independent rounded contributions, borders, partial tiles and batch offsets."""
    mx = import_mlx()
    if not nax_available(mx):
        pytest.skip("M5 NAX required")
    rng = np.random.default_rng(920)
    dtype = mx.float16 if compute_fp16 else mx.float32
    inputs = [
        mx.array(rng.standard_normal((2, 9, 7, width, 32), dtype=np.float32)) for _ in range(2)
    ]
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


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize(
    "shape",
    [
        (1, 128, 128, 128, 32),
        (1, 128, 160, 112, 32),
        (1, 16, 48, 96, 64),
        (1, 16, 48, 32, 32),
    ],
)
def test_convolution_sums_preserve_bias_and_spatial_order(
    paired: bool, shape: tuple[int, ...],
) -> None:
    """Check all 256 additions in every block, including repeated skip rows."""
    mx = import_mlx()
    if not nax_available(mx):
        pytest.skip("M5 NAX required")
    rng = np.random.default_rng(317)
    channels = shape[-1]
    filters = (channels, channels, 3, 3, 3)
    x = mx.array(rng.standard_normal(shape, dtype=np.float32))
    w = pack_weight(mx.array(rng.standard_normal(filters, dtype=np.float32)), mx)
    bias = rng.standard_normal(channels, dtype=np.float32)
    if paired:
        row = rng.standard_normal(shape[-2:], dtype=np.float32)
        data = np.broadcast_to(row, shape).copy()
        data[0, 15, 16, 31, -1] += 1
        skip = mx.array(data)
        sw = pack_weight(mx.array(rng.standard_normal(filters, dtype=np.float32)), mx)
        expected = nax_dual_conv3d(x, skip, w, sw, compute_fp16=False, mx=mx)
        actual, sums = nax_conv3d_with_sums(x, w, mx.array(bias), skip=(skip, sw), mx=mx)
    else:
        zero = mx.zeros((channels,), dtype=mx.float32)
        expected = nax_conv3d(x, w, zero, layout="ndhwc", mx=mx)
        actual, sums = nax_conv3d_with_sums(x, w, mx.array(bias), mx=mx)
    values = np.asarray(expected, dtype=np.float32)
    np.testing.assert_array_equal(
        np.asarray(actual, dtype=np.float32).view(np.uint32), values.view(np.uint32),
    )
    blocks = values.reshape(-1, 256, channels)
    ordered = np.zeros((len(blocks), channels), dtype=np.float32)
    for i in range(256):
        ordered += blocks[:, i, :] + bias
    np.testing.assert_array_equal(
        np.asarray(sums, dtype=np.float32).view(np.uint32),
        ordered[None, ..., None].view(np.uint32),
    )


@pytest.mark.parametrize(
    ("batch", "spatial", "channels"),
    [(2, (4, 8, 24), 32), (2, (4, 8, 24), 64), (4, (16, 48, 32), 32)],
)
def test_normalized_convolution_keeps_samples_independent(
    batch: int, spatial: tuple[int, int, int], channels: int,
) -> None:
    """Compare batched statistics and sums with separate materialized inputs."""
    mx = import_mlx()
    if not nax_available(mx):
        pytest.skip("M5 NAX required")
    rng = np.random.default_rng(973)
    # Dyadic values isolate partition indexing from the rounding of a separate affine.
    data = rng.integers(-12, 13, size=(batch, *spatial, channels)).astype(np.float32) / 8
    if batch == 4:
        # Distinct repeating rows hit the per-sample tables. One altered halo must miss.
        data[:] = data[:, :1, :1].copy()
        data[2, 7, 15, 31, -1] += 1
    data[1, 0, 0, 0, 0] = np.nan
    data[1, -1, -1, -1, -1] = np.inf
    mean = rng.integers(-4, 5, size=(batch, channels)).astype(np.float32) / 4
    scale = rng.integers(1, 9, size=(batch, channels)).astype(np.float32) / 4
    offsets = rng.integers(-8, 9, size=channels).astype(np.float32) / 8
    bias = rng.integers(-8, 9, size=channels).astype(np.float32) / 4
    activation = NaxActivation(
        mx.array(mean), mx.array(scale), mx.array(bias), mx.array(offsets),
        mx.array([0.125], dtype=mx.float32),
    )
    filters = rng.standard_normal((channels, channels, 3, 3, 3), dtype=np.float32)
    packed = pack_weight(mx.array(filters), mx)
    shift = mx.array(rng.standard_normal(channels, dtype=np.float32))
    values, sums = nax_conv3d_with_sums(
        mx.array(data), packed, shift, activation=activation, mx=mx,
    )
    for b in range(batch):
        raw = (data[b:b + 1] + offsets - mean[b]) * scale[b] + bias
        materialized = mx.array(np.maximum(raw, raw * 0.125))
        expected = nax_conv3d_with_sums(materialized, packed, shift, reuse_rows=False, mx=mx)
        for actual, reference in zip((values, sums), expected, strict=True):
            np.testing.assert_array_equal(
                np.asarray(actual[b:b + 1], dtype=np.float32).view(np.uint32),
                np.asarray(reference, dtype=np.float32).view(np.uint32),
            )
    with pytest.raises(ValueError, match="per-sample"):
        nax_conv3d_with_sums(mx.array(data[:1]), packed, shift, activation=activation, mx=mx)
    with pytest.raises(ValueError, match="partitions"):
        nax_conv3d_with_sums(mx.array(data[:, :1, :1, :-1]), packed, shift, mx=mx)


def test_repeated_conv_rows_preserve_halos_and_skip_rounding() -> None:
    """Check x-varying rows, one-channel halo changes and the block boundaries."""
    mx = import_mlx()
    if not nax_available(mx):
        pytest.skip("M5 NAX required")
    rng = np.random.default_rng(1024)
    shape = (1, 64, 64, 64, 64)
    row = rng.standard_normal((64, 64), dtype=np.float32)
    repeated = np.broadcast_to(row, shape).copy()
    for z, y, x in (
        (4, 7, 31), (6, 20, 32), (15, 16, 31), (16, 15, 32),
        (32, 32, 31), (48, 48, 0), (63, 62, 63),
    ):
        repeated[0, z, y, x, -1] += 3
    inputs = [mx.array(rng.standard_normal(shape, dtype=np.float32)), mx.array(repeated)]
    filters = [
        pack_weight(mx.array(rng.standard_normal((64, 64, 3, 3, 3), dtype=np.float32)), mx)
        for _ in inputs
    ]
    bias = mx.array(rng.standard_normal(64, dtype=np.float32))
    zero = mx.zeros((64,), dtype=mx.float32)

    def reference(index: int, offset: array) -> array:
        """Use the independently packed channels-first path."""
        values = mx.transpose(inputs[index], (0, 4, 1, 2, 3))
        result = nax_conv3d(values, filters[index], offset, mx=mx)
        return mx.transpose(result, (0, 2, 3, 4, 1))

    single = nax_conv3d(inputs[1], filters[1], bias, layout="ndhwc", mx=mx)
    dual = nax_dual_conv3d(
        inputs[0], inputs[1], filters[0], filters[1], compute_fp16=False, mx=mx,
    )
    for actual, expected in (
        (single, reference(1, bias)), (dual, reference(0, zero) + reference(1, zero)),
    ):
        np.testing.assert_array_equal(
            np.asarray(actual, dtype=np.float32).view(np.uint32),
            np.asarray(expected, dtype=np.float32).view(np.uint32),
        )


def test_padded_plane_preserves_nonfinite_filter_product() -> None:
    """A NaN weight still contributes when its entire input plane is padding."""
    mx = import_mlx()
    if not nax_available(mx):
        pytest.skip("M5 NAX required")
    weights = np.zeros((64, 64, 3, 3, 3), dtype=np.float32)
    weights[0, -1, 0, 1, 1] = np.nan
    packed = pack_weight(mx.array(weights), mx)
    x = mx.ones((1, 64, 64, 64, 64), dtype=mx.float32)
    y = nax_conv3d(x, packed, mx.zeros((64,), dtype=mx.float32), layout="ndhwc", mx=mx)
    plane = np.asarray(y[0, 0], dtype=np.float32)
    assert np.isnan(plane[..., 0]).all()
    assert (plane[..., 1:] == 0).all()


@pytest.mark.parametrize(
    ("batch", "width", "channels"),
    [(1, 128, 32), (1, 64, 64), (1, 32, 128), (2, 64, 64), (4, 32, 128)],
)
def test_concurrent_skip_matches_independent_convolutions(
    batch: int, width: int, channels: int,
) -> None:
    """Check both returned tensors and decoder arithmetic, including repeated background."""
    mx = import_mlx()
    if not nax_available(mx) or tf32_active():
        pytest.skip("M5 FP32 matrix products required")
    rng = np.random.default_rng(752)
    shape = (batch, width, width, width, channels)
    data = rng.standard_normal(shape, dtype=np.float32)
    data[:, :width // 2] = data[:, :1, :1].copy()
    # Change only the last channel in the fifth row of a stride-two footprint
    # and in the x halo shared by two segments.
    data[0, 9, 15, 31, -1] += 2
    data[0, 15, 19, 0, -1] -= 1
    x = mx.array(data)
    down = mx.array(rng.standard_normal((2 * channels, 3, 3, 3, channels), dtype=np.float32))
    w = mx.array(rng.standard_normal((channels, 3, 3, 3, channels), dtype=np.float32))
    packed = pack_weight(w, mx, layout="ndhwc")
    skip, result = nax_skip_and_downsample(x, packed, down, mx=mx)
    zero = mx.zeros((channels,), dtype=mx.float32)
    expected = nax_conv3d(x, packed, zero, layout="ndhwc", mx=mx)
    for a, b in ((result, mx.conv3d(x, down, stride=2, padding=1)), (skip, expected)):
        np.testing.assert_array_equal(
            np.asarray(a, dtype=np.float32).view(np.uint32),
            np.asarray(b, dtype=np.float32).view(np.uint32),
        )
    if channels != 128:
        left = mx.array(rng.standard_normal(shape, dtype=np.float32))
        actual, _ = nax_add_projected_skip(left, packed, skip, mx=mx)
        combined = nax_dual_conv3d(left, x, packed, packed, compute_fp16=False, mx=mx)
        np.testing.assert_array_equal(
            np.asarray(actual, dtype=np.float32).view(np.uint32),
            np.asarray(combined, dtype=np.float32).view(np.uint32),
        )


def test_input_activation_preserves_zero_padding_and_repeated_rows() -> None:
    """Use dyadic values so the separate affine expression has no intermediate rounding."""
    mx = import_mlx()
    if not nax_available(mx):
        pytest.skip("M5 NAX required")
    rng = np.random.default_rng(235)
    shape = (1, 128, 128, 128, 32)
    row = rng.integers(-16, 17, size=(128, 32)).astype(np.float32) / 8
    data = np.broadcast_to(row, shape).copy()
    data[0, 15, 32, 31, -1] += 1
    data[0, -1, -1, -1, 0] -= 1
    channels = np.arange(32, dtype=np.float32)
    mean = channels / 16
    scale = (channels - 8) / 8
    offsets = (channels - 12) / 4
    bias = (channels - 10) / 8
    active = NaxActivation(
        mx.array(mean[None]), mx.array(scale[None]), mx.array(bias),
        mx.array(offsets), mx.array([0.125], dtype=mx.float32),
    )
    packed = pack_weight(mx.array(rng.standard_normal((32, 32, 3, 3, 3), dtype=np.float32)), mx)
    shift = mx.array(rng.standard_normal(32, dtype=np.float32))
    raw = (data + offsets - mean) * scale + bias
    x = mx.array(np.maximum(raw, raw * 0.125))
    expected = nax_conv3d_with_sums(x, packed, shift, mx=mx)
    actual = nax_conv3d_with_sums(mx.array(data), packed, shift, activation=active, mx=mx)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(
            np.asarray(a, dtype=np.float32).view(np.uint32),
            np.asarray(b, dtype=np.float32).view(np.uint32),
        )


@pytest.mark.parametrize("layout", ["ncdhw", "ndhwc"])
def test_nax_group_norm_conv3d_matches_explicit_sequence(layout: ConvLayout) -> None:
    from medmlx_core.group_norm import group_norm_affine
    from medmlx_core.instance_norm import group_norm_affine_ndhwc
    from medmlx_core.nax_conv import nax_group_norm_conv3d

    mx = import_mlx()
    if not nax_available(mx):
        pytest.skip("M5 NAX required")
    rng = np.random.default_rng(19)
    shape = (1, 16, 4, 8, 8) if layout == "ncdhw" else (1, 4, 8, 8, 16)
    x = mx.array(rng.standard_normal(shape, dtype=np.float32) * 0.5)
    gn_w = mx.array(rng.standard_normal((16,), dtype=np.float32))
    gn_b = mx.array(rng.standard_normal((16,), dtype=np.float32))
    conv_w = mx.array(rng.standard_normal((16, 16, 3, 3, 3), dtype=np.float32) * 0.1)
    conv_b = mx.array(rng.standard_normal((16,), dtype=np.float32))
    packed = pack_weight(conv_w, mx)
    affine = (
        group_norm_affine(x, gn_w, gn_b, groups=4, eps=1e-5, mx=mx)
        if layout == "ncdhw"
        else group_norm_affine_ndhwc(x, gn_w, gn_b, groups=4, eps=1e-5, mx=mx)
    )
    expected = nax_conv3d(
        x, packed, conv_b, layout=layout, affine=affine, activation="silu", mx=mx
    )
    actual = nax_group_norm_conv3d(
        x, gn_w, gn_b, packed, conv_b, groups=4, eps=1e-5, layout=layout, activation="silu", mx=mx
    )
    mx.eval(expected, actual)
    np.testing.assert_allclose(
        np.asarray(actual, dtype=np.float32),
        np.asarray(expected, dtype=np.float32),
        rtol=0,
        atol=0,
    )

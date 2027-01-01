"""Parity tests for native_group_norm activations, residual epilogue, and error guards."""

from __future__ import annotations

from typing import Literal, cast

import mlx.core as mx
import numpy as np
import pytest
from numpy.typing import NDArray

from medmlx_core import ops, precision
from medmlx_core.group_norm import native_group_norm, native_group_norm_eligible
from medmlx_core.typing import ArrayEvaluator, MlxRuntime

_MX = cast(MlxRuntime, mx)
_eval = cast(ArrayEvaluator, vars(mx)["eval"])


def _ref_group_norm(
    x: NDArray[np.floating],
    weight: NDArray[np.float32],
    bias: NDArray[np.float32],
    *,
    groups: int,
    eps: float = 1e-5,
) -> NDArray[np.float64]:
    b, c, d, h, w = x.shape
    x64 = x.astype(np.float64).reshape(b, groups, c // groups, d, h, w)
    mean = x64.mean(axis=(2, 3, 4, 5), keepdims=True)
    var = x64.var(axis=(2, 3, 4, 5), keepdims=True)
    normed = ((x64 - mean) / np.sqrt(var + eps)).reshape(b, c, d, h, w)
    return (
        normed * weight.astype(np.float64)[None, :, None, None, None]
        + bias.astype(np.float64)[None, :, None, None, None]
    )


@pytest.mark.parametrize(
    ("activation", "with_residual", "in_dtype", "out_dtype"),
    [
        ("none", False, mx.float32, mx.float32),
        ("none", True, mx.float16, mx.float32),
        ("silu", False, mx.float32, mx.float16),
        ("silu", True, mx.float16, mx.float16),
        ("relu", False, mx.float16, mx.float16),
        ("relu", True, mx.float32, mx.float32),
        ("leaky_relu", False, mx.float32, mx.float16),
        ("leaky_relu", True, mx.float16, mx.float32),
    ],
)
def test_native_group_norm_epilogue_matches_reference(
    activation: Literal["none", "silu", "relu", "leaky_relu"],
    with_residual: bool,
    in_dtype: mx.Dtype,
    out_dtype: mx.Dtype,
) -> None:
    rng = np.random.default_rng(123 + len(activation) + int(with_residual))
    shape = (2, 16, 4, 8, 8)
    x_np = rng.normal(0.5, 1.4, size=shape).astype(
        np.float16 if in_dtype == mx.float16 else np.float32
    )
    w_np = rng.normal(1.0, 0.3, size=(16,)).astype(np.float32)
    b_np = rng.normal(0.0, 0.3, size=(16,)).astype(np.float32)
    res_np = (
        rng.normal(-0.3, 0.8, size=shape).astype(
            np.float16 if in_dtype == mx.float16 else np.float32
        )
        if with_residual
        else None
    )

    out = native_group_norm(
        mx.array(x_np),
        mx.array(w_np),
        mx.array(b_np),
        groups=8,
        eps=1e-5,
        mx=_MX,
        activation=activation,
        leaky_slope=0.02,
        residual=None if res_np is None else mx.array(res_np),
        output_dtype=out_dtype,
    )
    _eval(out)
    assert out.dtype == out_dtype

    expected = _ref_group_norm(x_np, w_np, b_np, groups=8, eps=1e-5)
    if res_np is not None:
        expected = expected + res_np.astype(np.float64)
    if activation == "silu":
        expected = expected / (1.0 + np.exp(-expected))
    elif activation == "relu":
        expected = np.maximum(expected, 0.0)
    elif activation == "leaky_relu":
        expected = np.where(expected >= 0.0, expected, expected * 0.02)
    expected_f32 = expected.astype(np.float32)

    atol = 3e-3 if (in_dtype == mx.float16 or out_dtype == mx.float16) else 1e-5
    rtol = 3e-3 if (in_dtype == mx.float16 or out_dtype == mx.float16) else 1e-5
    np.testing.assert_allclose(
        np.asarray(out.astype(mx.float32), dtype=np.float32), expected_f32, rtol=rtol, atol=atol
    )


@pytest.mark.parametrize(
    ("shape", "with_residual"),
    [((1, 1, 1, 1, 4), False), ((1, 1, 1, 1, 4), True), ((1, 2, 4, 4, 4), False)],
)
@pytest.mark.parametrize("dtype", [mx.float16, mx.float32])
def test_native_group_norm_small_buffers(
    shape: tuple[int, ...], with_residual: bool, dtype: mx.Dtype
) -> None:
    # MLX can put a small input or just the unused residual in constant memory.
    rng = np.random.default_rng(157)
    x = mx.array(rng.normal(size=shape), dtype=dtype)
    w = rng.normal(size=shape[1]).astype(np.float32)
    b = rng.normal(size=shape[1]).astype(np.float32)
    residual = x if with_residual else None
    out = native_group_norm(
        x,
        mx.array(w),
        mx.array(b),
        groups=1,
        eps=1e-5,
        mx=_MX,
        residual=residual,
        output_dtype=mx.float32,
    )
    x_np = np.asarray(x, dtype=np.float32)
    expected = _ref_group_norm(x_np, w, b, groups=1)
    if with_residual:
        expected += x_np
    np.testing.assert_allclose(np.asarray(out, dtype=np.float32), expected, rtol=1e-5, atol=1e-5)


def test_native_group_norm_validation_errors() -> None:
    x = mx.ones((1, 8, 2, 2, 2), dtype=mx.float32)
    w = mx.ones((8,), dtype=mx.float32)
    b = mx.zeros((8,), dtype=mx.float32)
    with pytest.raises(ValueError, match="either silu=True or activation"):
        native_group_norm(x, w, b, groups=4, eps=1e-5, silu=True, mx=_MX, activation="relu")
    with pytest.raises(ValueError, match="residual shape"):
        native_group_norm(
            x, w, b, groups=4, eps=1e-5, mx=_MX, residual=mx.ones((1, 8, 2, 2, 4), dtype=mx.float32)
        )
    with pytest.raises(ValueError, match="float16/float32 output_dtype"):
        native_group_norm(x, w, b, groups=4, eps=1e-5, mx=_MX, output_dtype=mx.int32)
    with pytest.raises(ValueError, match="weight shape"):
        native_group_norm(x, mx.ones((4,), dtype=mx.float32), b, groups=4, eps=1e-5, mx=_MX)


@pytest.mark.parametrize("bad_groups", [-1, 0])
def test_group_norm_and_precision_operators_reject_non_positive_groups(bad_groups: int) -> None:
    x = mx.zeros((1, 4, 2, 2, 2), dtype=mx.float32)
    w = mx.ones((4,), dtype=mx.float32)
    b = mx.zeros((4,), dtype=mx.float32)
    with pytest.raises(ValueError, match="positive"):
        ops.group_norm_ncdhw(x, w, b, num_groups=bad_groups, eps=1e-5, mx=_MX)
    assert not native_group_norm_eligible(x, bad_groups)
    op = precision.Float32Operators(_MX, groups=bad_groups, eps=1e-5)
    with pytest.raises(ValueError, match="positive group"):
        op.norm(x, w, b)


def test_group_norm_affine_from_partials_matches_full_affine() -> None:
    from medmlx_core.group_norm import (
        GROUP_NORM_CHUNK,
        group_norm_affine,
        group_norm_affine_from_partials,
    )

    rng = np.random.default_rng(77)
    x_np = rng.standard_normal((1, 8, 4, 4, 4), dtype=np.float32)
    w_np = rng.standard_normal((8,), dtype=np.float32)
    b_np = rng.standard_normal((8,), dtype=np.float32)
    x = mx.array(x_np)
    w = mx.array(w_np)
    b = mx.array(b_np)
    expected = group_norm_affine(x, w, b, groups=2, eps=1e-5, mx=_MX)

    spatial = 64
    size = 4 * spatial
    chunks = -(-size // GROUP_NORM_CHUNK)
    partials_np = np.zeros((1, 2, chunks, 2), dtype=np.float32)
    grouped = x_np.reshape(1, 2, size)
    for g in range(2):
        shift = grouped[0, g, 0]
        for c in range(chunks):
            sl = grouped[0, g, c * GROUP_NORM_CHUNK : (c + 1) * GROUP_NORM_CHUNK] - shift
            partials_np[0, g, c, 0] = sl.sum(dtype=np.float32)
            partials_np[0, g, c, 1] = np.square(sl, dtype=np.float32).sum(dtype=np.float32)

    head = mx.reshape(x[0], (8, spatial))
    actual = group_norm_affine_from_partials(
        head,
        mx.array(partials_np.reshape(-1)),
        w,
        b,
        batch=1,
        groups=2,
        channels=8,
        size=size,
        anchor_channel_stride=spatial,
        eps=1e-5,
        mx=_MX,
    )
    _MX.eval(expected, actual)
    np.testing.assert_allclose(
        np.asarray(actual, dtype=np.float32),
        np.asarray(expected, dtype=np.float32),
        rtol=1e-6,
        atol=1e-6,
    )


@pytest.mark.parametrize("dtype", [mx.float16, mx.float32])
def test_depth_slabs_give_the_bits_of_the_whole_volume(dtype: mx.Dtype) -> None:
    # Runtimes that never hold the whole volume reduce it slab by slab. Each 128 x 128
    # plane is one chunk, and the outlier would expose a different centering.
    from medmlx_core.group_norm import (
        group_norm_affine,
        group_norm_affine_from_moments,
        group_norm_moments,
    )

    rng = np.random.default_rng(31)
    x_np = rng.normal(0.3, 1.0, size=(1, 8, 10, 128, 128)).astype(np.float32)
    x_np[:, :, 0, 0, 0] = 150.0
    x = mx.array(x_np).astype(dtype)
    weight, bias = (mx.array(rng.normal(size=8).astype(np.float32)) for _ in range(2))
    whole = group_norm_affine(x, weight, bias, groups=2, eps=1e-5, mx=_MX)
    slabs = [
        group_norm_moments(mx.contiguous(x[:, :, start:stop]), groups=8, mx=_MX)
        for start, stop in ((0, 8), (8, 10))
    ]
    slabbed = group_norm_affine_from_moments(
        mx.concatenate(slabs, axis=2), weight, bias,
        batch=1, groups=2, channels=8, size=4 * 10 * 128 * 128, eps=1e-5, mx=_MX,
    )
    np.testing.assert_array_equal(
        np.asarray(slabbed, dtype=np.float32), np.asarray(whole, dtype=np.float32)
    )


def test_outlying_first_voxel_keeps_statistics_precise() -> None:
    # Padded scan corners sit tens of standard deviations from the group mean.
    from medmlx_core.group_norm import group_norm_affine

    x_np = np.random.default_rng(9).normal(0.0, 1.0, size=(2, 16, 32, 32, 32)).astype(np.float32)
    x_np[:, :, 0, 0, 0] = 150.0
    affine = group_norm_affine(
        mx.array(x_np), mx.ones((16,)), mx.zeros((16,)), groups=4, eps=1e-5, mx=_MX
    )
    variance = x_np.astype(np.float64).reshape(2, 4, -1).var(axis=-1)
    expected = np.repeat(1.0 / np.sqrt(variance + 1e-5), 4, axis=1)
    actual = np.asarray(affine, dtype=np.float32).reshape(2, 16, 2)[..., 0]
    np.testing.assert_allclose(actual, expected, rtol=2e-6)

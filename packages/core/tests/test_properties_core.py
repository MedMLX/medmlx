"""Property-based and boundary tests for shared ``medmlx-core`` primitives."""

from __future__ import annotations

import math
import os
import subprocess
import sys
import typing
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from medmlx_core import (
    files,
    flash_attention,
    group_norm,
    metal_resample,
    nax_conv,
    ops,
    postprocess,
    precision,
    precision_tiers,
    small_channel_conv,
    transforms,
    upsample,
    volumes,
)
from medmlx_core.errors import InvalidInputError
from medmlx_core.typing import MlxRuntime

_MX = typing.cast(MlxRuntime, mx)


def _softmax(x: np.ndarray, _offsets: np.ndarray) -> np.ndarray:
    shifted = x - x.max(axis=0, keepdims=True)
    exp = np.exp(shifted)
    return (exp / exp.sum(axis=0, keepdims=True)).astype(np.float32)


def test_spacing_grid_rejects_empty_pixdim() -> None:
    with pytest.raises(InvalidInputError):
        transforms.spacing_grid(np.eye(4), (4, 4, 4), ())


@given(
    shape=st.tuples(
        st.integers(min_value=2, max_value=10),
        st.integers(min_value=2, max_value=10),
        st.integers(min_value=2, max_value=10),
    ),
    spacing_out=st.tuples(
        st.floats(min_value=0.5, max_value=3.0, allow_nan=False, allow_infinity=False),
        st.floats(min_value=0.5, max_value=3.0, allow_nan=False, allow_infinity=False),
        st.floats(min_value=0.5, max_value=3.0, allow_nan=False, allow_infinity=False),
    ),
)
def test_spacing_grid_outputs_positive_shape_and_invertible_affine(
    shape: tuple[int, int, int],
    spacing_out: tuple[float, float, float],
) -> None:
    affine, out_shape = transforms.spacing_grid(np.eye(4), shape, spacing_out)
    assert all(dim >= 1 for dim in out_shape)
    assert affine.shape == (4, 4)
    assert abs(float(np.linalg.det(affine[:3, :3]))) > 0.0


@pytest.mark.parametrize("scale", [0.0, 1e-40, -1e-40, 1e-4, -1e-4])
def test_bundle_resample_handles_zeros_and_subnormals_without_nan(scale: float) -> None:
    shape = (4, 4, 4)
    data = np.zeros((3, *shape), dtype=np.float32)
    data[0] = np.float32(1e-40) if scale == 0 else np.float32(scale)
    data[1] = np.float32(-1e-42)
    data[2] = np.float32(1e-43)
    src = np.eye(4)
    dst, out_shape = transforms.spacing_grid(src, shape, (1.0, 1.0, 1.0))
    out, _ = metal_resample.bundle_resample(
        data, src, dst, out_shape, arithmetic="paired", argmax=True
    )
    assert out.shape == (1, *out_shape)
    assert np.all(np.isfinite(out))


@pytest.mark.parametrize(
    ("channels", "depth", "seed"),
    [(2, 4, 0), (4, 5, 17), (6, 6, 42)],
)
def test_metal_resample_softmax_argmax_matches_cpu_oracle(
    channels: int, depth: int, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    shape = (depth, 6, 6)
    data = rng.standard_normal((channels, *shape)).astype(np.float32)
    winners = rng.integers(0, channels, size=shape)
    zz, yy, xx = np.meshgrid(
        np.arange(shape[0]), np.arange(shape[1]), np.arange(shape[2]), indexing="ij"
    )
    data[winners, zz, yy, xx] += 8.0
    src = np.diag([1.5, 1.5, 2.0, 1.0])
    dst, out_shape = transforms.spacing_grid(src, shape, (1.2, 1.2, 1.5))
    gpu_out, _ = metal_resample.bundle_resample(
        data, src, dst, out_shape, arithmetic="paired", argmax=True, softmax=_softmax
    )
    plan = transforms.resample_plan(src, dst, shape, out_shape, arithmetic="paired")
    assert plan is not None
    cpu_out = np.full((1, *out_shape), np.nan, dtype=np.float32)
    coords = plan.axis_indices() if plan.separable else None
    transforms.resolve_sample_rounding(
        cpu_out, data, plan, coords, (0, 0, 0), "bilinear", True, _softmax
    )
    np.testing.assert_array_equal(gpu_out, cpu_out)


def test_nax_conv3d_rejects_upsample_with_non_unit_stride() -> None:
    x = mx.zeros((1, 4, 4, 4, 16), dtype=mx.float16)
    w = mx.zeros((16, 2, 2, 2, 16), dtype=mx.float16)
    packed = nax_conv.pack_upsample_weight(w, _MX, layout="ndhwc")
    bias = mx.zeros((16,), dtype=mx.float16)
    with pytest.raises(ValueError, match="upsample"):
        nax_conv.nax_conv3d(
            x, packed, bias, stride=(2, 1, 1), upsample=True, layout="ndhwc", mx=_MX
        )


@pytest.mark.parametrize(("batch", "depth", "seed"), [(1, 5, 0), (2, 7, 13)])
def test_nax_conv3d_ncdhw_non_mod4_depth_matches_conv3d(
    batch: int, depth: int, seed: int
) -> None:
    if not nax_conv.nax_available(_MX):
        pytest.skip("M5 NAX required")
    rng = np.random.default_rng(seed)
    x_np = (rng.standard_normal((batch, 16, depth, 5, 5)) * 0.25).astype(np.float16)
    w_np = (rng.standard_normal((16, 3, 3, 3, 16)) * 0.1).astype(np.float16)
    x = _MX.array(x_np)
    w_ndhwc = _MX.array(w_np)
    bias = _MX.zeros((16,), dtype=_MX.float16)
    packed = nax_conv.pack_weight(w_ndhwc, _MX, layout="ndhwc")
    actual = nax_conv.nax_conv3d(x, packed, bias, layout="ncdhw", mx=_MX)
    expected_ndhwc = _MX.conv3d(ops.to_ndhwc(x, _MX), w_ndhwc, padding=1)
    expected = ops.to_ncdhw(expected_ndhwc, _MX)
    _MX.eval(actual, expected)
    np.testing.assert_allclose(
        np.asarray(actual, dtype=np.float32),
        np.asarray(expected, dtype=np.float32),
        atol=5e-2,
        rtol=5e-2,
    )


@pytest.mark.parametrize("bad_groups", [-1, 0])
def test_group_norm_and_precision_operators_reject_non_positive_groups(bad_groups: int) -> None:
    x = mx.zeros((1, 4, 2, 2, 2), dtype=mx.float32)
    w = mx.ones((4,), dtype=mx.float32)
    b = mx.zeros((4,), dtype=mx.float32)
    with pytest.raises(ValueError, match="positive"):
        ops.group_norm_ncdhw(x, w, b, num_groups=bad_groups, eps=1e-5, mx=_MX)
    assert not group_norm.native_group_norm_eligible(x, bad_groups)
    op = precision.Float32Operators(_MX, groups=bad_groups, eps=1e-5)
    with pytest.raises(ValueError, match="positive group"):
        op.norm(x, w, b)


@pytest.mark.parametrize(("groups", "depth"), [(1, 2), (2, 4), (4, 6)])
def test_group_norm_ncdhw_zero_transpose_matches_native(
    groups: int, depth: int
) -> None:
    rng = np.random.default_rng(groups * 31 + depth)
    x = mx.array(rng.standard_normal((1, 8, depth, 4, 4)).astype(np.float32))
    w = mx.array(rng.uniform(0.5, 2.0, size=(8,)).astype(np.float32))
    b = mx.array(rng.uniform(-1.0, 1.0, size=(8,)).astype(np.float32))
    fast = ops.group_norm_ncdhw(x, w, b, num_groups=groups, eps=1e-5, mx=_MX)
    native = group_norm.native_group_norm(x, w, b, groups=groups, eps=1e-5, silu=False, mx=_MX)
    _MX.eval(fast, native)
    np.testing.assert_allclose(
        np.asarray(fast, dtype=np.float32),
        np.asarray(native, dtype=np.float32),
        atol=1e-5,
        rtol=1e-5,
    )


@pytest.mark.parametrize(("in_c", "out_c"), [(1, 1), (2, 4), (3, 5), (4, 8)])
def test_small_channel_conv3d_matches_mx_conv3d(in_c: int, out_c: int) -> None:
    rng = np.random.default_rng(in_c * 17 + out_c)
    x = mx.array(rng.standard_normal((1, 4, 5, 5, in_c)).astype(np.float32))
    w = mx.array(rng.standard_normal((out_c, 3, 3, 3, in_c)).astype(np.float32))
    actual = small_channel_conv.small_channel_conv3d(x, w, None, layout="ndhwc", mx=_MX)
    expected = _MX.conv3d(x, w, padding=1)
    _MX.eval(actual, expected)
    np.testing.assert_allclose(
        np.asarray(actual, dtype=np.float32),
        np.asarray(expected, dtype=np.float32),
        atol=1e-5,
        rtol=1e-5,
    )


def test_write_atomic_respects_overwrite_contract(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "file.bin"
    files.write_atomic(target, lambda p: p.write_bytes(b"initial"))
    assert target.read_bytes() == b"initial"
    with pytest.raises(FileExistsError):
        files.write_atomic(target, lambda p: p.write_bytes(b"replaced"), overwrite=False)
    assert target.read_bytes() == b"initial"
    files.write_atomic(target, lambda p: p.write_bytes(b"replaced"), overwrite=True)
    assert target.read_bytes() == b"replaced"


@pytest.mark.parametrize("keep_ties", [False, True])
def test_keep_largest_component_preserves_ties_and_idempotence(keep_ties: bool) -> None:
    rng = np.random.default_rng(29)
    mask = rng.random((12, 12, 12)) > 0.78
    first = postprocess.keep_largest_component(mask, keep_ties=keep_ties)
    second = postprocess.keep_largest_component(first, keep_ties=keep_ties)
    assert first.shape == mask.shape
    assert first.dtype == np.bool_
    assert np.all(first <= mask)
    np.testing.assert_array_equal(first, second)
    empty = postprocess.keep_largest_component(np.zeros((4, 4, 4), dtype=np.bool_))
    assert not np.any(empty)


@pytest.mark.parametrize("mode", ["bilinear", "nearest"])
@pytest.mark.parametrize("skip_first", [False, True])
@pytest.mark.parametrize("with_skip", [False, True])
@pytest.mark.parametrize(("h", "w"), [(1, 1), (2, 5), (6, 4)])
def test_upsample_concat2d_matches_numpy_reference(
    mode: typing.Literal["bilinear", "nearest"],
    skip_first: bool,
    with_skip: bool,
    h: int,
    w: int,
) -> None:
    rng = np.random.default_rng(h * 31 + w)
    x_np = rng.standard_normal((1, h, w, 3)).astype(np.float32)
    skip_np = rng.standard_normal((1, 2 * h, 2 * w, 2)).astype(np.float32) if with_skip else None
    out = upsample.upsample_concat2d(
        _MX.array(x_np),
        _MX.array(skip_np) if skip_np is not None else None,
        mode=mode,
        skip_first=skip_first,
        mx=_MX,
    )
    _MX.eval(out)
    out_np = np.asarray(out, dtype=np.float32)
    assert out_np.shape == (1, 2 * h, 2 * w, 3 + (2 if with_skip else 0))
    if with_skip:
        assert skip_np is not None
        skip_slice = out_np[..., :2] if skip_first else out_np[..., 3:]
        np.testing.assert_array_equal(skip_slice, skip_np)
    if mode == "nearest":
        expected_up = np.repeat(np.repeat(x_np, 2, axis=1), 2, axis=2)
        up_slice = out_np[..., 2:] if (with_skip and skip_first) else out_np[..., :3]
        np.testing.assert_array_equal(up_slice, expected_up)
    else:
        fy = np.minimum(
            np.arange(2 * h, dtype=np.float32) * np.float32((h - 1) / (2 * h - 1)),
            h - 1,
        )
        fx = np.minimum(
            np.arange(2 * w, dtype=np.float32) * np.float32((w - 1) / (2 * w - 1)),
            w - 1,
        )
        y0 = np.floor(fy).astype(np.intp)
        y1 = np.ceil(fy).astype(np.intp)
        x0 = np.floor(fx).astype(np.intp)
        x1 = np.ceil(fx).astype(np.intp)
        wy = (fy - y0)[:, None, None]
        wx = (fx - x0)[None, :, None]
        expected_up = (
            (1.0 - wy) * (1.0 - wx) * x_np[:, y0][:, :, x0]
            + (1.0 - wy) * wx * x_np[:, y0][:, :, x1]
            + wy * (1.0 - wx) * x_np[:, y1][:, :, x0]
            + wy * wx * x_np[:, y1][:, :, x1]
        ).astype(np.float32)
        up_slice = out_np[..., 2:] if (with_skip and skip_first) else out_np[..., :3]
        np.testing.assert_allclose(up_slice, expected_up, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("dtype_name", ["float32", "float16"])
@pytest.mark.parametrize("heads", [1, 2])
@pytest.mark.parametrize("length", [32, 64])
def test_flash_attention_matches_scaled_dot_product_attention(
    dtype_name: str, heads: int, length: int
) -> None:
    dtype = _MX.float16 if dtype_name == "float16" else _MX.float32
    if dtype == _MX.float16 and not nax_conv.nax_available(_MX):
        pytest.skip("M5 NAX required for float16 flash attention")
    rng = np.random.default_rng(heads * 100 + length)
    q = _MX.array(rng.standard_normal((1, length, heads * 32)) * 0.25, dtype=dtype)
    k = _MX.array(rng.standard_normal((1, length, heads * 32)) * 0.25, dtype=dtype)
    v = _MX.array(rng.standard_normal((1, length, heads * 32)) * 0.25, dtype=dtype)
    assert flash_attention.flash_eligible(q, k, heads, _MX)
    scale = 1.0 / math.sqrt(32.0)
    actual = flash_attention.flash_attention(q, k, v, heads=heads, scale=scale, mx=_MX)
    qh, kh, vh = (
        _MX.transpose(_MX.reshape(t, (1, length, heads, 32)), (0, 2, 1, 3)) for t in (q, k, v)
    )
    ref_h = _MX.fast.scaled_dot_product_attention(
        qh.astype(_MX.float32), kh.astype(_MX.float32), vh.astype(_MX.float32), scale=scale
    )
    ref = _MX.reshape(_MX.transpose(ref_h, (0, 2, 1, 3)), (1, length, heads * 32)).astype(dtype)
    _MX.eval(actual, ref)
    tol = 5e-3 if dtype == _MX.float16 else 1e-4
    np.testing.assert_allclose(
        np.asarray(actual, dtype=np.float32),
        np.asarray(ref, dtype=np.float32),
        atol=tol,
        rtol=tol,
    )


def test_read_monai_volume_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "sample.nii.gz"
    arr = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    affine = np.diag([1.5, 2.0, 2.5, 1.0])
    volumes.write_volume(path, arr, affine, dtype=np.float32)
    vol = volumes.read_monai_volume(path)
    np.testing.assert_array_equal(vol.data, arr)
    np.testing.assert_array_equal(vol.affine, affine)


def test_parse_precision_accepts_a_runtime_own_tiers() -> None:
    tiers = ("source-fp32", "fast-fp16")
    assert precision_tiers.parse_precision("fast-fp16", tiers) == "fast-fp16"
    assert precision_tiers.parse_precision("tf32") == "tf32"
    for value in ("tf32", None):
        with pytest.raises(InvalidInputError, match="must be one of 'source-fp32', 'fast-fp16'"):
            precision_tiers.parse_precision(value, tiers)


def test_precision_tiers_cast_and_tf32_opt_in() -> None:
    bf16 = _MX.ones((1, 3, 4, 4), dtype=_MX.bfloat16)
    assert precision_tiers.cast_visual_input(bf16, "source-fp32", mx=_MX).dtype == _MX.float32
    assert precision_tiers.cast_visual_input(bf16, "tf32", mx=_MX).dtype == _MX.float32
    fp32 = _MX.ones((1, 3, 4, 4), dtype=_MX.float32)
    assert precision_tiers.cast_visual_input(fp32, "fast-bf16", mx=_MX).dtype == _MX.bfloat16

    env = os.environ.copy()
    env.pop("MLX_ENABLE_TF32", None)
    code = (
        "from medmlx_core.precision_tiers import require_runtime, reduced_float32_matmul\n"
        "try:\n"
        "    require_runtime('tf32')\n"
        "except Exception as exc:\n"
        "    assert 'not active' in str(exc), exc\n"
        "else:\n"
        "    assert reduced_float32_matmul()\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_nax_single_slab_and_flash_disable_env(monkeypatch: pytest.MonkeyPatch) -> None:
    assert not nax_conv.nax_single_slab(1, 160, 160, 128, 96, exact=True)
    assert nax_conv.nax_single_slab(1, 16, 16, 16, 32, exact=True)

    q = _MX.zeros((1, 32, 32), dtype=_MX.float16)
    k = _MX.zeros((1, 32, 32), dtype=_MX.float16)
    monkeypatch.setenv("TEST_DISABLE_FLASH_NAX", "0")
    assert not flash_attention.flash_eligible(q, k, 1, _MX, disable_env="TEST_DISABLE_FLASH_NAX")


def test_binary_mask_slices_bound_foreground_in_array_axis_order() -> None:
    mask = np.zeros((7, 12, 15), dtype=np.bool_)
    mask[1, 2, 3] = mask[5, 8, 9] = True
    for view in (
        mask, np.asfortranarray(mask), mask.transpose(2, 0, 1)[13::-2],
        np.broadcast_to(mask[1:2], mask.shape),
    ):
        occupied = np.nonzero(view)
        expected = tuple(slice(int(axis.min()), int(axis.max()) + 1) for axis in occupied)
        assert postprocess.binary_mask_slices(view) == expected
    assert postprocess.binary_mask_slices(mask[:0]) is None


def test_keep_largest_component_handles_zero_dim_and_noncanonical_bool_bytes() -> None:
    noncanonical = np.array([2, 1], dtype=np.uint8).view(np.bool_)
    np.testing.assert_array_equal(
        postprocess.keep_largest_component(noncanonical),
        np.array([True, True], dtype=np.bool_),
    )
    zero_dim = postprocess.keep_largest_component(np.array(True, dtype=np.bool_))
    assert zero_dim.shape == () and bool(zero_dim) is True


@pytest.mark.parametrize("stride", [3, 4])
@pytest.mark.parametrize("transposed", [False, True])
def test_strided_chunks_match_full_anisotropic_convolution(stride: int, transposed: bool) -> None:
    values = mx.reshape(mx.arange(14 * 8 * 6, dtype=mx.float32), (1, 1, 14, 8, 6))
    weight = mx.ones((1, 1, 3, 3, 3))

    def convolve(splits: int) -> mx.array:
        if transposed:
            return ops.split_conv_transpose3d_ncdhw(
                values, weight, None, padding=1, output_padding=1, stride=stride,
                num_splits=splits, dim_split=0, mx=_MX,
            )
        return ops.split_conv3d_ncdhw(
            values, weight, None, padding=1, stride=stride, num_splits=splits, dim_split=0, mx=_MX,
        )

    np.testing.assert_array_equal(
        np.asarray(convolve(2), dtype=np.float32), np.asarray(convolve(1), dtype=np.float32)
    )


@pytest.mark.parametrize(
    ("length", "splits", "stride", "transposed"),
    [
        (12, 6, 1, False),
        (12, 6, 2, False),
        (12, 6, 2, True),
        (10, 2, 2, False),
        (9, 3, 2, True),
    ],
)
def test_split_conv_matches_full_when_split_size_is_smaller_than_overlap(
    length: int, splits: int, stride: int, transposed: bool,
) -> None:
    values = mx.reshape(mx.arange(length * 8 * 6, dtype=mx.float32), (1, 1, length, 8, 6))
    weight = mx.ones((1, 1, 3, 3, 3))

    def convolve(num_splits: int) -> mx.array:
        if transposed:
            return ops.split_conv_transpose3d_ncdhw(
                values, weight, None, padding=1, output_padding=stride - 1, stride=stride,
                num_splits=num_splits, dim_split=0, mx=_MX,
            )
        return ops.split_conv3d_ncdhw(
            values, weight, None, padding=1, stride=stride, num_splits=num_splits, dim_split=0,
            mx=_MX,
        )

    np.testing.assert_array_equal(
        np.asarray(convolve(splits), dtype=np.float32),
        np.asarray(convolve(1), dtype=np.float32),
    )


def test_precision_layers_returns_identical_classes_across_call_forms() -> None:
    from importlib import import_module

    nn = import_module("mlx.nn")
    assert (
        precision_tiers.precision_layers()
        is precision_tiers.precision_layers(mx=_MX)
        is precision_tiers.precision_layers(nn, mx=_MX)
    )


@pytest.mark.parametrize("dim_split", [0, 1, 2])
@pytest.mark.parametrize("output_padding", [0, 1])
def test_split_conv_transpose3d_matches_unsplit_across_all_axes(
    dim_split: int, output_padding: int,
) -> None:
    rng = np.random.default_rng(17 + dim_split * 3 + output_padding)
    values = mx.array(rng.standard_normal((1, 2, 8, 6, 4), dtype=np.float32))
    weight = mx.array(rng.standard_normal((2, 2, 3, 3, 3), dtype=np.float32))
    bias = mx.array(rng.standard_normal((2,), dtype=np.float32))
    unsplit = ops.conv_transpose3d_ncdhw(
        values, weight, bias, padding=1, output_padding=output_padding, stride=2, mx=_MX,
    )
    splits = 4 if dim_split == 0 else 2
    split_out = ops.split_conv_transpose3d_ncdhw(
        values, weight, bias, padding=1, output_padding=output_padding, stride=2,
        num_splits=splits, dim_split=dim_split, mx=_MX,
    )
    assert tuple(split_out.shape) == tuple(unsplit.shape)
    np.testing.assert_allclose(
        np.asarray(split_out, dtype=np.float32),
        np.asarray(unsplit, dtype=np.float32),
        rtol=1e-5, atol=1e-5,
    )


@pytest.mark.parametrize("kernel_shape", [(3, 1, 3), (1, 3, 3)])
@pytest.mark.parametrize("transposed", [False, True])
def test_split_conv_odd_stride2_and_asymmetric_kernels_match_unsplit(
    kernel_shape: tuple[int, int, int], transposed: bool,
) -> None:
    rng = np.random.default_rng(41)
    values = mx.array(rng.standard_normal((1, 2, 9, 9, 6), dtype=np.float32))
    weight = mx.array(rng.standard_normal((2, 2, *kernel_shape), dtype=np.float32))
    dim_split = 0 if kernel_shape[0] == 3 else 1
    if transposed:
        unsplit = ops.conv_transpose3d_ncdhw(
            values, weight, None, padding=1, output_padding=1, stride=2, mx=_MX,
        )
        split_out = ops.split_conv_transpose3d_ncdhw(
            values, weight, None, padding=1, output_padding=1, stride=2,
            num_splits=3, dim_split=dim_split, mx=_MX,
        )
    else:
        unsplit = ops.conv3d_ncdhw(values, weight, None, padding=1, stride=2, mx=_MX)
        split_out = ops.split_conv3d_ncdhw(
            values, weight, None, padding=1, stride=2,
            num_splits=3, dim_split=dim_split, mx=_MX,
        )
    assert tuple(split_out.shape) == tuple(unsplit.shape)
    np.testing.assert_allclose(
        np.asarray(split_out, dtype=np.float32),
        np.asarray(unsplit, dtype=np.float32),
        rtol=1e-5, atol=1e-5,
    )

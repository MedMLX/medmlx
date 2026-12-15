"""Shared Metal 2D rotary position embedding primitives."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

from medmlx_core.typing import MetalKernel, MlxRuntime

if TYPE_CHECKING:
    from mlx.core import array as Array


_ROTARY_QK_SOURCE = r"""
uint p = thread_position_in_grid.x;
uint t = thread_position_in_grid.y;
uint bh = thread_position_in_grid.z;
uint h = bh % q_shape[1];
uint b = bh / q_shape[1];
uint d = p * 2;
size_t qi = b * q_strides[0] + h * q_strides[1] + t * q_strides[2] + d * q_strides[3];
size_t ki = b * k_strides[0] + h * k_strides[1] + t * k_strides[2] + d * k_strides[3];
complex64_t f = freq[t * freq_strides[0] + p * freq_strides[1]];
complex64_t qv{float(q[qi]), float(q[qi + q_strides[3]])};
complex64_t kv{float(k[ki]), float(k[ki + k_strides[3]])};
complex64_t qr = qv * f;
complex64_t kr = kv * f;
size_t o = (size_t(bh) * q_shape[2] + t) * q_shape[3] + d;
qo[o] = Q(qr.real); qo[o + 1] = Q(qr.imag);
ko[o] = K(kr.real); ko[o + 1] = K(kr.imag);
"""

_AXIAL_ROPE_SOURCE = r"""
const uint HALF = dims[0], ROW_LEN = dims[1], TABLE_ROWS = dims[2];
const uint ROTATE_ROWS = dims[3], TOTAL_PAIRS = dims[4];
uint i = thread_position_in_grid.x;
if (i >= TOTAL_PAIRS) return;
uint p = i % HALF;
uint row = i / HALF;
uint lk = row % ROW_LEN;
uint j = 2u * i;
float real = inp[j];
float imag = inp[j + 1];
if (lk < ROTATE_ROWS) {
    uint c = (lk % TABLE_ROWS) * HALF + p;
    float co = cosb[c];
    float si = sinb[c];
    float rec = real * co;
    float ims = imag * si;
    float res = real * si;
    float imc = imag * co;
    out[j] = rec - ims;
    out[j + 1] = res + imc;
} else {
    out[j] = real;
    out[j + 1] = imag;
}
"""


@lru_cache(maxsize=4)
def _rotary_qk_kernel(mx: MlxRuntime) -> MetalKernel:
    return mx.fast.metal_kernel(
        name="medmlx_strided_rotary_qk",
        input_names=["q", "k", "freq"],
        output_names=["qo", "ko"],
        source=_ROTARY_QK_SOURCE,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=4)
def _axial_rope_kernel(mx: MlxRuntime) -> MetalKernel:
    return mx.fast.metal_kernel(
        name="medmlx_axial_rope_fp32",
        input_names=["inp", "cosb", "sinb", "dims"],
        output_names=["out"],
        header="#pragma clang fp contract(off)\n",
        compile_options={"math_mode": "safe"},
        source=_AXIAL_ROPE_SOURCE,
    )


def rotary_qk(
    q: Array, k: Array, freqs: Array, *, mx: MlxRuntime
) -> tuple[Array, Array]:
    """Rotate matching ``(B, heads, tokens, channels)`` tensors with complex64 frequencies."""
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError(f"rotary_qk requires 4D q and k, got shapes {q.shape} and {k.shape}")
    if tuple(int(s) for s in q.shape) != tuple(int(s) for s in k.shape):
        raise ValueError(f"rotary_qk requires matching shapes, got {q.shape} and {k.shape}")
    allowed = (mx.float16, mx.bfloat16, mx.float32)
    if q.dtype not in allowed or k.dtype not in allowed:
        raise ValueError(
            f"rotary_qk requires floating q/k dtypes, got {q.dtype} and {k.dtype}"
        )
    if min(int(s) for s in q.shape) <= 0:
        raise ValueError(f"rotary_qk requires positive tensor dimensions, got {q.shape}")
    channels = int(q.shape[-1])
    if channels % 2 != 0:
        raise ValueError(f"rotary_qk requires even head dimension, got {channels}")
    pairs = channels // 2
    tokens = int(q.shape[-2])
    if freqs.dtype != mx.complex64 or tuple(int(s) for s in freqs.shape) != (tokens, pairs):
        raise ValueError(
            f"rotary_qk requires complex64 freqs with shape ({tokens}, {pairs}), "
            f"got {freqs.shape} dtype {freqs.dtype}"
        )
    outputs = _rotary_qk_kernel(mx)(
        inputs=[q, k, freqs],
        template=[("Q", q.dtype), ("K", k.dtype)],
        output_shapes=[tuple(int(s) for s in q.shape), tuple(int(s) for s in k.shape)],
        output_dtypes=[q.dtype, k.dtype],
        grid=(pairs, tokens, int(q.shape[0]) * int(q.shape[1])),
        threadgroup=(min(pairs, 32), min(tokens, 4), 1),
    )
    return outputs[0], outputs[1]


def _can_fuse_rope(
    x: Array, cos: Array, sin: Array, rows: int, mx: MlxRuntime
) -> bool:
    return (
        x.ndim >= 2
        and 0 < int(x.size) <= 2**31 - 1
        and int(x.shape[-1]) % 2 == 0
        and x.dtype == cos.dtype == sin.dtype == mx.float32
        and cos.ndim == 2
        and int(cos.shape[0]) > 0
        and tuple(int(s) for s in cos.shape) == tuple(int(s) for s in sin.shape)
        and int(cos.shape[1]) == int(x.shape[-1]) // 2
        and 0 < rows <= int(x.shape[-2])
        and rows % int(cos.shape[0]) == 0
    )


def _launch_axial_rope(
    x: Array, cos: Array, sin: Array, rotate_rows: int, mx: MlxRuntime
) -> Array:
    half = int(x.shape[-1]) // 2
    row_len = int(x.shape[-2])
    table_rows = int(cos.shape[0])
    total_pairs = int(x.size) // 2
    dims = mx.array([half, row_len, table_rows, rotate_rows, total_pairs], dtype=mx.uint32)
    return _axial_rope_kernel(mx)(
        inputs=[x, cos, sin, dims],
        grid=(total_pairs, 1, 1),
        threadgroup=(min(256, total_pairs), 1, 1),
        output_shapes=[tuple(int(s) for s in x.shape)],
        output_dtypes=[mx.float32],
        stream=mx.gpu,
    )[0]


def apply_rope(x: Array, cos: Array, sin: Array, *, mx: MlxRuntime) -> Array:
    """Rotate adjacent ``(real, imag)`` channel pairs for ``x`` shaped ``(..., L, D)``."""
    if x.ndim < 2 or int(x.shape[-1]) % 2 != 0:
        raise ValueError(f"apply_rope requires >=2D input with even trailing dim, got {x.shape}")
    if (
        cos.ndim == 2
        and int(cos.shape[0]) == int(x.shape[-2])
        and _can_fuse_rope(x, cos, sin, int(x.shape[-2]), mx)
    ):
        return _launch_axial_rope(x, cos, sin, int(x.shape[-2]), mx)
    pairs = mx.reshape(x, (*x.shape[:-1], -1, 2))
    real, imag = pairs[..., 0], pairs[..., 1]
    rotated = mx.stack([real * cos - imag * sin, real * sin + imag * cos], axis=-1)
    return mx.reshape(rotated, tuple(int(s) for s in x.shape))


def apply_rope_keys(
    k: Array, cos: Array, sin: Array, rows: int, *, mx: MlxRuntime
) -> Array:
    """Rotate the leading ``rows`` spatial tokens and copy trailing pointer keys unchanged."""
    if k.ndim < 2 or int(k.shape[-1]) % 2 != 0:
        raise ValueError(f"apply_rope_keys requires >=2D input with even last dim, got {k.shape}")
    if rows <= 0 or rows > int(k.shape[-2]) or rows % int(cos.shape[0]) != 0:
        raise ValueError(
            f"rows={rows} must be positive, <= {int(k.shape[-2])}, "
            f"and divisible by cos.shape[0]={int(cos.shape[0])}"
        )
    if _can_fuse_rope(k, cos, sin, rows, mx):
        return _launch_axial_rope(k, cos, sin, rows, mx)
    repeats = rows // int(cos.shape[0])
    if repeats != 1:
        cos, sin = mx.tile(cos, (repeats, 1)), mx.tile(sin, (repeats, 1))
    rotated = apply_rope(k[..., :rows, :], cos, sin, mx=mx)
    if rows < int(k.shape[-2]):
        return mx.concatenate([rotated, k[..., rows:, :]], axis=-2)
    return rotated


__all__ = ["apply_rope", "apply_rope_keys", "rotary_qk"]

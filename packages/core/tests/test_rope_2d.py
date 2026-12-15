"""Tests for ``medmlx_core.rope_2d``."""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray

from medmlx_core.rope_2d import apply_rope, apply_rope_keys, rotary_qk
from medmlx_core.runtime import import_mlx

type FloatArray = NDArray[np.float32]


def _numpy_rotary_qk(
    q: FloatArray, k: FloatArray, freqs: NDArray[np.complex64]
) -> tuple[FloatArray, FloatArray]:
    qc = (q[..., 0::2] + 1j * q[..., 1::2]) * freqs[None, None, :, :]
    kc = (k[..., 0::2] + 1j * k[..., 1::2]) * freqs[None, None, :, :]
    qo = np.empty_like(q)
    ko = np.empty_like(k)
    qo[..., 0::2], qo[..., 1::2] = qc.real, qc.imag
    ko[..., 0::2], ko[..., 1::2] = kc.real, kc.imag
    return qo, ko


def test_rotary_qk_handles_strided_inputs_and_matches_complex_reference() -> None:
    mx = import_mlx()
    rng = np.random.default_rng(7)
    q_np = rng.standard_normal((2, 3, 5, 8), dtype=np.float32)
    k_np = rng.standard_normal((2, 3, 5, 8), dtype=np.float32)
    angles = rng.uniform(-np.pi, np.pi, size=(5, 4)).astype(np.float32)
    freqs_np = (np.cos(angles) + 1j * np.sin(angles)).astype(np.complex64)

    q_strided = mx.transpose(mx.array(np.swapaxes(q_np, 1, 2).copy()), (0, 2, 1, 3))
    k_strided = mx.transpose(mx.array(np.swapaxes(k_np, 1, 2).copy()), (0, 2, 1, 3))
    qo, ko = rotary_qk(q_strided, k_strided, mx.array(freqs_np), mx=mx)
    mx.eval(qo, ko)

    exp_q, exp_k = _numpy_rotary_qk(q_np, k_np, freqs_np)
    np.testing.assert_allclose(cast(FloatArray, np.asarray(qo)), exp_q, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(cast(FloatArray, np.asarray(ko)), exp_k, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(("seq_len", "table_len", "rot_rows"), [(6, 6, 6), (10, 4, 8)])
def test_axial_rope_and_keys_dynamic_shapes_preserve_trailing_tokens(
    seq_len: int, table_len: int, rot_rows: int
) -> None:
    mx = import_mlx()
    rng = np.random.default_rng(13 + seq_len)
    x_np = rng.standard_normal((2, 3, seq_len, 8), dtype=np.float32)
    cos_np = rng.standard_normal((table_len, 4), dtype=np.float32)
    sin_np = rng.standard_normal((table_len, 4), dtype=np.float32)

    x_mx = mx.array(x_np)
    cos_mx = mx.array(cos_np)
    sin_mx = mx.array(sin_np)
    if seq_len == table_len:
        actual = apply_rope(x_mx, cos_mx, sin_mx, mx=mx)
    else:
        actual = apply_rope_keys(x_mx, cos_mx, sin_mx, rot_rows, mx=mx)
    mx.eval(actual)
    actual_np = cast(FloatArray, np.asarray(actual))

    if rot_rows < seq_len:
        np.testing.assert_array_equal(actual_np[..., rot_rows:, :], x_np[..., rot_rows:, :])
    repeats = rot_rows // table_len
    cos_tiled = np.tile(cos_np, (repeats, 1))
    sin_tiled = np.tile(sin_np, (repeats, 1))
    pairs = x_np[..., :rot_rows, :].reshape(2, 3, rot_rows, 4, 2)
    real, imag = pairs[..., 0], pairs[..., 1]
    expected = np.stack(
        [real * cos_tiled - imag * sin_tiled, real * sin_tiled + imag * cos_tiled], axis=-1
    ).reshape(2, 3, rot_rows, 8)
    np.testing.assert_allclose(actual_np[..., :rot_rows, :], expected, atol=1e-6, rtol=1e-6)


def test_rope_rejects_bad_shapes_and_dtypes() -> None:
    mx = import_mlx()
    q = mx.zeros((1, 2, 4, 8), dtype=mx.float32)
    k = mx.zeros((1, 2, 4, 8), dtype=mx.float32)
    with pytest.raises(ValueError, match="complex64"):
        rotary_qk(q, k, mx.zeros((4, 4), dtype=mx.float32), mx=mx)
    with pytest.raises(ValueError, match="even head dimension"):
        bad = mx.zeros((1, 2, 4, 7), dtype=mx.float32)
        rotary_qk(bad, bad, mx.zeros((4, 3), dtype=mx.complex64), mx=mx)

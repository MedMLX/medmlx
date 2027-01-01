"""Parity and eligibility tests for ``medmlx_core.flash_attention``."""

from __future__ import annotations

import math

import numpy as np
import pytest

from medmlx_core import flash_attention, nax_conv
from medmlx_core.runtime import import_mlx


@pytest.mark.parametrize("dtype_name", ["float32", "float16"])
def test_flash_attention_matches_scaled_dot_product_attention(
    dtype_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    mx = import_mlx()
    dtype = mx.float16 if dtype_name == "float16" else mx.float32
    if dtype == mx.float16 and not nax_conv.nax_available(mx):
        pytest.skip("M5 NAX required for float16 flash attention")
    heads, length = 2, 64
    rng = np.random.default_rng(heads * 100 + length)
    q = mx.array(rng.standard_normal((1, length, heads * 32)) * 0.25, dtype=dtype)
    k = mx.array(rng.standard_normal((1, length, heads * 32)) * 0.25, dtype=dtype)
    v = mx.array(rng.standard_normal((1, length, heads * 32)) * 0.25, dtype=dtype)
    assert flash_attention.flash_eligible(q, k, heads, mx)
    if dtype == mx.float16:
        monkeypatch.setenv("TEST_DISABLE_FLASH_NAX", "0")
        assert not flash_attention.flash_eligible(
            q, k, heads, mx, disable_env="TEST_DISABLE_FLASH_NAX"
        )
    scale = 1.0 / math.sqrt(32.0)
    actual = flash_attention.flash_attention(q, k, v, heads=heads, scale=scale, mx=mx)
    qh, kh, vh = (
        mx.transpose(mx.reshape(t, (1, length, heads, 32)), (0, 2, 1, 3)) for t in (q, k, v)
    )
    ref_h = mx.fast.scaled_dot_product_attention(
        qh.astype(mx.float32), kh.astype(mx.float32), vh.astype(mx.float32), scale=scale
    )
    ref = mx.reshape(mx.transpose(ref_h, (0, 2, 1, 3)), (1, length, heads * 32)).astype(dtype)
    mx.eval(actual, ref)
    tol = 5e-3 if dtype == mx.float16 else 1e-4
    np.testing.assert_allclose(
        np.asarray(actual, dtype=np.float32),
        np.asarray(ref, dtype=np.float32),
        atol=tol,
        rtol=tol,
    )

"""Tests for ``medmlx_core.resize_2d``."""

from __future__ import annotations

from typing import Protocol, cast

import numpy as np
import pytest
from numpy.typing import NDArray

from medmlx_core.resize_2d import interpolate_bicubic, interpolate_bilinear
from medmlx_core.runtime import import_mlx

type FloatArray = NDArray[np.float32]


class _TorchTensor(Protocol):
    def numpy(self) -> FloatArray: ...


class _TorchFunctional(Protocol):
    def interpolate(
        self,
        input: _TorchTensor,
        *,
        size: tuple[int, int],
        mode: str,
        align_corners: bool,
        antialias: bool = False,
    ) -> _TorchTensor: ...


class _TorchNN(Protocol):
    functional: _TorchFunctional


class _TorchModule(Protocol):
    nn: _TorchNN

    def from_numpy(self, array: FloatArray) -> _TorchTensor: ...


@pytest.mark.parametrize(
    ("shape", "target", "antialias"),
    [
        ((2, 3, 13, 17), (31, 29), False),
        ((2, 3, 13, 17), (5, 8), False),
        ((1, 2, 1, 7), (11, 3), False),
        ((1, 1, 64, 64), (16, 16), True),
        ((1, 2, 9, 7), (9, 7), False),
    ],
)
def test_interpolate_bilinear_matches_torch_and_supports_strided_inputs(
    shape: tuple[int, ...], target: tuple[int, int], antialias: bool
) -> None:
    torch = cast(_TorchModule, pytest.importorskip("torch"))
    mx = import_mlx()
    rng = np.random.default_rng(sum(shape) + sum(target))
    image = rng.standard_normal(shape, dtype=np.float32)
    expected = (
        torch.nn.functional.interpolate(
            torch.from_numpy(image.reshape(-1, 1, *shape[-2:])),
            size=target,
            mode="bilinear",
            align_corners=False,
            antialias=antialias,
        )
        .numpy()
        .reshape(*shape[:-2], *target)
    )
    axes = (*range(len(shape) - 2), len(shape) - 1, len(shape) - 2)
    strided = mx.transpose(mx.array(image.swapaxes(-1, -2).copy()), axes)
    actual = interpolate_bilinear(strided, target, antialias=antialias, mx=mx)
    mx.eval(actual)
    np.testing.assert_allclose(
        cast(FloatArray, np.asarray(actual)), expected, atol=3e-6, rtol=2e-6
    )


@pytest.mark.parametrize(
    ("shape", "target"),
    [((1, 2, 8, 8), (16, 16)), ((1, 3, 15, 11), (7, 9)), ((1, 2, 8, 8), (8, 8))],
)
def test_interpolate_bicubic_matches_torch(
    shape: tuple[int, int, int, int], target: tuple[int, int]
) -> None:
    torch = cast(_TorchModule, pytest.importorskip("torch"))
    mx = import_mlx()
    rng = np.random.default_rng(target[0] * 31 + target[1])
    image = rng.standard_normal(shape, dtype=np.float32)
    expected = torch.nn.functional.interpolate(
        torch.from_numpy(image), size=target, mode="bicubic", align_corners=False
    ).numpy()
    actual = interpolate_bicubic(mx.array(image), target, mx=mx)
    mx.eval(actual)
    np.testing.assert_allclose(
        cast(FloatArray, np.asarray(actual)), expected, atol=3e-6, rtol=2e-6
    )


def test_resize_2d_rejects_invalid_shapes() -> None:
    mx = import_mlx()
    with pytest.raises(ValueError, match="at least 2D"):
        interpolate_bilinear(mx.zeros((4,), dtype=mx.float32), (2, 2), mx=mx)
    with pytest.raises(ValueError, match="non-negative"):
        interpolate_bicubic(mx.zeros((1, 1, 4, 4), dtype=mx.float32), (-1, 2), mx=mx)

"""Ordered float32 convolution against independent float64 arithmetic."""

from itertools import product
from typing import cast

import numpy as np
import numpy.typing as npt
import pytest

from medmlx_core.precision import Float32Operators
from medmlx_core.runtime import import_mlx
from medmlx_core.typing import MlxRuntime

type Float64Array = npt.NDArray[np.float64]


def _reference(
    values: Float64Array, weight: Float64Array, bias: Float64Array, padding: int, stride: int
) -> Float64Array:
    padded = np.pad(values, [(0, 0), (0, 0), *[(padding, padding)] * 3])
    kernel = weight.shape[2:]
    shape = [(n - k) // stride + 1 for n, k in zip(padded.shape[2:], kernel, strict=True)]
    result = np.zeros((values.shape[0], weight.shape[0], *shape)) + bias[None, :, None, None, None]
    for z, y, x in product(*(range(k) for k in kernel)):
        window = padded[
            :,
            :,
            z : z + stride * shape[0] : stride,
            y : y + stride * shape[1] : stride,
            x : x + stride * shape[2] : stride,
        ]
        result += np.einsum("bidhw,oi->bodhw", window, weight[:, :, z, y, x])
    return result


@pytest.mark.parametrize(
    ("batch", "inputs", "outputs", "spatial", "kernel", "stride", "padding"),
    [
        pytest.param(2, 5, 7, (5, 6, 7), 3, 1, 1, id="batched-channel-tails"),
        pytest.param(1, 4, 6, (6, 5, 7), 5, 1, 2, id="more-taps-than-threads"),
        pytest.param(1, 48, 40, (9, 10, 11), 3, 2, 1, id="strided-large-map"),
        pytest.param(1, 48, 48, (9, 10, 11), 3, 1, 1, id="48-channel-full-resolution-tile"),
        pytest.param(1, 3, 13, (4, 3, 5), 1, 1, 0, id="pointwise"),
    ],
)
def test_conv_matches_float64_reference(
    batch: int,
    inputs: int,
    outputs: int,
    spatial: tuple[int, int, int],
    kernel: int,
    stride: int,
    padding: int,
) -> None:
    mx = cast(MlxRuntime, import_mlx())
    rng = np.random.default_rng(kernel * 100 + outputs)
    values = rng.normal(size=(batch, inputs, *spatial)).astype(np.float32)
    weight = rng.normal(size=(outputs, inputs, kernel, kernel, kernel)).astype(np.float32)
    bias = rng.normal(size=(outputs,)).astype(np.float32)

    actual = Float32Operators(mx, 1, 1e-5).conv(
        mx.array(values), mx.array(weight), mx.array(bias), padding=padding, stride=stride
    )
    mx.eval(actual)

    expected = _reference(
        values.astype(np.float64),
        weight.astype(np.float64),
        bias.astype(np.float64),
        padding,
        stride,
    )
    np.testing.assert_allclose(np.array(actual, dtype=np.float32), expected, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("kernel", [(3, 3, 3), (2, 4, 4), (3, 3, 4)])
def test_virtual_padding_matches_explicit_zeros(kernel: tuple[int, int, int]) -> None:
    """Cover the highest mask bit, larger footprints and wholly padded positions."""
    mx = cast(MlxRuntime, import_mlx())
    ops = Float32Operators(mx, 1, 1e-5)
    rng = np.random.default_rng(517)
    values = rng.standard_normal((2, 5, 3, 5, 8), dtype=np.float32)
    weight = mx.array(rng.standard_normal((7, 5, *kernel), dtype=np.float32))
    bias = mx.array(rng.standard_normal(7, dtype=np.float32))
    pads = (3, 1, 4)
    steps = (1, 2, 3)
    padded = np.pad(values, [(0, 0), (0, 0), *((p, p) for p in pads)])
    actual = ops.conv(mx.array(values), weight, bias, padding=pads, stride=steps)
    expected = ops.conv(mx.array(padded), weight, bias, padding=0, stride=steps)
    np.testing.assert_array_equal(
        np.asarray(actual).view(np.uint32), np.asarray(expected).view(np.uint32)
    )


@pytest.mark.parametrize("width", [0, 3])
def test_padding_with_empty_or_nonfinite_input(width: int) -> None:
    """Wholly padded voxels stay zero even when the first input is NaN."""
    mx = cast(MlxRuntime, import_mlx())
    ops = Float32Operators(mx, 1, 1e-5)
    values = np.ones((2, 1, 1, 2, width), dtype=np.float32)
    if width:
        values.flat[0] = np.nan
    weight = mx.ones((1, 1, 3, 3, 3))
    padded = np.pad(values, [(0, 0), (0, 0), (3, 3), (3, 3), (3, 3)])
    actual = ops.conv(mx.array(values), weight, None, padding=3, stride=1)
    expected = ops.conv(mx.array(padded), weight, None, padding=0, stride=1)
    np.testing.assert_array_equal(
        np.asarray(actual).view(np.uint32), np.asarray(expected).view(np.uint32)
    )


def test_conv_uses_updated_weights() -> None:
    mx = cast(MlxRuntime, import_mlx())
    values = mx.ones((1, 1, 2, 2, 2))
    weight = mx.ones((1, 1, 1, 1, 1))
    op = Float32Operators(mx, 1, 1e-5)
    for scale in (1, 3):
        weight[:] = scale
        output = op.conv(values, weight, None, padding=0, stride=1)
        np.testing.assert_array_equal(
            np.asarray(output, dtype=np.float32), np.full(values.shape, scale)
        )

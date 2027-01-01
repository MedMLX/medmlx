"""Independent Torch decoder oracles, including the repeated 48-cubed operation."""

from collections.abc import Callable
from typing import Literal, cast

import numpy as np
import pytest
from fixture_cases import HostArray
from numerical import assert_reference

from medmlx_core import upsample
from medmlx_core.runtime import import_mlx


@pytest.mark.parametrize(
    ("input_shape", "out_channels", "with_bias", "strided"),
    [
        ((1, 4, 48, 48, 48), 3, True, False),
        ((2, 5, 3, 4, 6), 7, False, True),
        pytest.param((1, 64, 12, 12, 12), 64, True, False, id="renal-64-channels"),
    ],
)
def test_deconv2x_matches_torch_repeated(
    input_shape: tuple[int, int, int, int, int],
    out_channels: int,
    with_bias: bool,
    strided: bool,
) -> None:
    """Check phase views and renal channel counts that allow reduced-precision matmul."""

    from medmlx_core.upsample import deconv2x_ncdhw

    mx = import_mlx()
    pytest.importorskip("torch")
    import torch

    from_numpy = cast(Callable[[HostArray], torch.Tensor], vars(torch)["from_numpy"])
    rng = np.random.default_rng(617)
    values = rng.normal(size=input_shape).astype(np.float32)
    weight = rng.normal(size=(input_shape[1], out_channels, 2, 2, 2)).astype(np.float32)
    bias = rng.normal(size=out_channels).astype(np.float32) if with_bias else None
    expected = torch.nn.functional.conv_transpose3d(
        from_numpy(values),
        weight=from_numpy(weight),
        bias=from_numpy(bias) if bias is not None else None,
        stride=2,
    ).numpy()

    native_values, native_weight = mx.array(values), mx.array(weight)
    if strided:
        native_values, native_weight = [
            mx.array(v.swapaxes(1, 4).copy()).swapaxes(1, 4) for v in (values, weight)
        ]
    native_bias = mx.array(bias) if bias is not None else None
    for _ in range(3):
        actual = deconv2x_ncdhw(native_values, native_weight, native_bias, mx=mx)
        mx.eval(actual)
        host = cast(HostArray, np.asarray(actual))
        assert_reference(host, expected, budget="dot")


@pytest.mark.parametrize("mode", ["bilinear", "nearest"])
@pytest.mark.parametrize(("with_skip", "skip_first"), [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize(("h", "w"), [(1, 1), (2, 5)])
def test_upsample_concat2d_matches_numpy_reference(
    mode: Literal["bilinear", "nearest"],
    with_skip: bool,
    skip_first: bool,
    h: int,
    w: int,
) -> None:
    mx = import_mlx()
    rng = np.random.default_rng(h * 31 + w)
    x_np = rng.standard_normal((1, h, w, 3)).astype(np.float32)
    skip_np = rng.standard_normal((1, 2 * h, 2 * w, 2)).astype(np.float32) if with_skip else None
    out = upsample.upsample_concat2d(
        mx.array(x_np),
        mx.array(skip_np) if skip_np is not None else None,
        mode=mode,
        skip_first=skip_first,
        mx=mx,
    )
    mx.eval(out)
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

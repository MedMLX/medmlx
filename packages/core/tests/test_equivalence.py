"""Independent upstream outputs for shared helpers, without reference frameworks at runtime."""

import importlib
from typing import cast

import numpy as np
import pytest
from fixture_cases import ArrayCase, HostArray, array_cases, load_fixture, run_array_case
from numerical import assert_reference, helper_budget

from medmlx_core.runtime import import_mlx

mx = import_mlx()

_, CASES = array_cases()
ARRAY_CASES = [
    (name, case)
    for name, cases in CASES.items()
    for case in cases
    if case.error is None or case.function == "group_norm_ncdhw"
]
# Pinned upstream MONAI MaisiConvolution wrapped negative chunk starts when
# split_size < overlap on x=(1, 2, 8, 6, 4); compare those fixed cases against
# the unsplit PyTorch-matching non-wrapping axis-0 fixture (identical x, wt, bias,
# padding=1, stride=2, output_padding=1) whose unsplit equivalence is verified below.
_UNSPLIT_REFERENCE_OVERRIDES = {
    ("ops", "split_conv_transpose3d_ncdhw_14"): "split_conv_transpose3d_ncdhw_12__output_0",
    ("ops", "split_conv3d_ncdhw_15"): "conv3d_ncdhw_3__output_0",
    ("ops", "split_conv_transpose3d_ncdhw_16"): "split_conv_transpose3d_ncdhw_12__output_0",
}


@pytest.mark.parametrize(
    ("name", "case"), ARRAY_CASES, ids=[f"{name}.{case.id}" for name, case in ARRAY_CASES]
)
def test_upstream_outputs(name: str, case: ArrayCase) -> None:
    metadata, arrays = load_fixture(name)
    module = importlib.import_module(f"medmlx_core.{name}")
    if case.error is not None:
        with pytest.raises(case.error):
            run_array_case(module, case, arrays, mx)
        return
    record = next(record for record in metadata.cases if record.id == case.id)
    value = run_array_case(module, case, arrays, mx)
    if value is None:
        assert record.outputs == ()
        return
    mx.eval(value)
    values = value if isinstance(value, tuple) else (value,)
    assert len(values) == len(record.outputs)
    for actual, key in zip(values, record.outputs, strict=True):
        expected_key = _UNSPLIT_REFERENCE_OVERRIDES.get((name, case.id), key)
        assert_reference(
            cast(HostArray, np.asarray(actual)),
            arrays[expected_key],
            budget=helper_budget(name, case.function),
        )
        if case.function == "_moments" and key == record.outputs[1]:
            assert (np.asarray(actual) >= 0).all(), "Population variance must be nonnegative"


def test_split_conv_transpose_override_reference_matches_unsplit() -> None:
    from medmlx_core import ops

    _metadata, arrays = load_fixture("ops")
    unsplit = ops.conv_transpose3d_ncdhw(
        mx.array(arrays["x"]),
        mx.array(arrays["wt"]),
        mx.array(arrays["bias"]),
        padding=1,
        stride=2,
        output_padding=1,
        mx=mx,
    )
    mx.eval(unsplit)
    assert_reference(
        cast(HostArray, np.asarray(unsplit)),
        arrays["split_conv_transpose3d_ncdhw_12__output_0"],
        budget=helper_budget("ops", "conv_transpose3d_ncdhw"),
    )


@pytest.mark.parametrize("stride", [3, 4])
@pytest.mark.parametrize("transposed", [False, True])
def test_strided_chunks_match_full_anisotropic_convolution(stride: int, transposed: bool) -> None:
    from medmlx_core import ops

    values = mx.reshape(mx.arange(14 * 8 * 6, dtype=mx.float32), (1, 1, 14, 8, 6))
    weight = mx.ones((1, 1, 3, 3, 3))

    def convolve(splits: int) -> object:
        if transposed:
            return ops.split_conv_transpose3d_ncdhw(
                values, weight, None, padding=1, output_padding=1, stride=stride,
                num_splits=splits, dim_split=0, mx=mx,
            )
        return ops.split_conv3d_ncdhw(
            values, weight, None, padding=1, stride=stride, num_splits=splits, dim_split=0, mx=mx,
        )

    np.testing.assert_array_equal(
        np.asarray(convolve(2), dtype=np.float32), np.asarray(convolve(1), dtype=np.float32)
    )

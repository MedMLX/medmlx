"""Tests for shared ``medmlx_core.postprocess`` connected-component and bounding-box helpers."""

from __future__ import annotations

import numpy as np
import pytest

from medmlx_core import postprocess


@pytest.mark.parametrize("keep_ties", [False, True])
def test_keep_largest_component_preserves_ties_and_idempotence(keep_ties: bool) -> None:
    mask = np.zeros((5, 5, 5), dtype=np.bool_)
    mask[0:2, 0:2, 0] = True  # 4-voxel component A
    mask[3:5, 3:5, 4] = True  # 4-voxel component B (exact tie)
    mask[2, 2, 2] = True  # 1-voxel smaller component
    first = postprocess.keep_largest_component(mask, keep_ties=keep_ties)
    second = postprocess.keep_largest_component(first, keep_ties=keep_ties)
    assert first.shape == mask.shape
    assert first.dtype == np.bool_
    assert np.all(first <= mask)
    assert not first[2, 2, 2]
    assert int(first.sum()) == (8 if keep_ties else 4)
    np.testing.assert_array_equal(first, second)
    empty = postprocess.keep_largest_component(np.zeros((4, 4, 4), dtype=np.bool_))
    assert not np.any(empty)


def test_binary_mask_slices_bound_foreground_in_array_axis_order() -> None:
    mask = np.zeros((7, 12, 15), dtype=np.bool_)
    mask[1, 2, 3] = mask[5, 8, 9] = True
    for view in (
        mask,
        np.asfortranarray(mask),
        mask.transpose(2, 0, 1)[13::-2],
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

"""Tests for ``medmlx_core.hole_fill``."""

from __future__ import annotations

from collections import deque
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray

from medmlx_core.hole_fill import fill_small_holes_fp32, small_components
from medmlx_core.runtime import import_mlx

type FloatArray = NDArray[np.float32]
type BoolArray = NDArray[np.bool_]


def _reference_fill_small_holes(scores: FloatArray, max_area: int) -> FloatArray:
    out = scores.copy()
    flat = out.reshape(-1, scores.shape[-2], scores.shape[-1])
    height, width = scores.shape[-2:]
    neighbors = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    for plane in flat:
        visited = np.zeros((height, width), dtype=np.bool_)
        for r0 in range(height):
            for c0 in range(width):
                if visited[r0, c0] or not (plane[r0, c0] <= 0.0):
                    continue
                queue: deque[tuple[int, int]] = deque([(r0, c0)])
                visited[r0, c0] = True
                component: list[tuple[int, int]] = []
                while queue:
                    r, c = queue.popleft()
                    component.append((r, c))
                    for dr, dc in neighbors:
                        nr, nc = r + dr, c + dc
                        if (
                            0 <= nr < height
                            and 0 <= nc < width
                            and not visited[nr, nc]
                            and plane[nr, nc] <= 0.0
                        ):
                            visited[nr, nc] = True
                            queue.append((nr, nc))
                if len(component) <= max_area:
                    for r, c in component:
                        plane[r, c] = np.float32(0.1)
    return out


def test_small_components_selects_eight_connected_regions_by_area() -> None:
    mx = import_mlx()
    mask_np = np.zeros((2, 5, 5), dtype=np.bool_)
    mask_np[0, 0, 0] = True
    mask_np[0, 1, 1] = True  # Diagonal 8-connected pair -> area 2
    mask_np[0, 3, 2:5] = True  # Area 3
    mask_np[1, 0:2, 0:2] = True  # Area 4 (isolated per plane)

    selected = small_components(mx.array(mask_np), 2, mx=mx)
    mx.eval(selected)
    actual = cast(BoolArray, np.asarray(selected))
    expected = np.zeros_like(mask_np)
    expected[0, 0, 0] = True
    expected[0, 1, 1] = True
    np.testing.assert_array_equal(actual, expected)

    none_selected = small_components(mx.array(mask_np), 0, mx=mx)
    mx.eval(none_selected)
    assert not bool(mx.any(none_selected).item())


@pytest.mark.parametrize("max_area", [1, 3, 4])
def test_fill_small_holes_fp32_matches_reference_including_subnormals_and_strides(
    max_area: int,
) -> None:
    mx = import_mlx()
    plane0 = np.full((6, 6), 1.0, dtype=np.float32)
    plane0[1, 1] = 0.0
    plane0[2, 2] = -0.0
    plane0[4, 3:5] = -2.0
    plane0[3, 4] = -1e-40  # Negative subnormal must be treated as background (<= 0).
    plane1 = np.full((6, 6), 2.0, dtype=np.float32)
    plane1[1:3, 1:3] = 0.0
    plane1[0, 5] = np.nan
    plane1[5, 0] = -np.inf
    # Positive subnormal (> 0) must stay untouched even though Metal float ops flush subnormals.
    pos_sub = np.uint32(0x00000001).view(np.float32)
    plane1[4, 4] = pos_sub

    planes = np.stack([plane0, plane1], axis=0)[None]
    strided = mx.transpose(mx.array(planes.swapaxes(-1, -2).copy()), (0, 1, 3, 2))
    actual = cast(FloatArray, np.asarray(fill_small_holes_fp32(strided, max_area, mx=mx)))
    expected = _reference_fill_small_holes(planes, max_area)
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    valid = ~np.isnan(expected)
    np.testing.assert_array_equal(actual[valid], expected[valid])


def test_hole_fill_rejects_invalid_inputs() -> None:
    mx = import_mlx()
    with pytest.raises(ValueError, match="Boolean"):
        small_components(mx.zeros((4, 4), dtype=mx.float32), 2, mx=mx)
    with pytest.raises(ValueError, match="max_area"):
        small_components(mx.zeros((4, 4), dtype=mx.bool_), -1, mx=mx)
    with pytest.raises(ValueError, match="FP32"):
        fill_small_holes_fp32(mx.zeros((4, 4), dtype=mx.float16), 2, mx=mx)
    with pytest.raises(ValueError, match="positive integer"):
        fill_small_holes_fp32(mx.zeros((4, 4), dtype=mx.float32), 0, mx=mx)

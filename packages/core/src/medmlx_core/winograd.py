"""Shared Winograd F(6, 3) Metal kernels with prepared filters, bit-exact to ``mx.conv2d``.

Unified from ``lung-nodule-mlx`` and ``musclemap-mlx``. MLX 0.32's ``conv2d``
transforms filters on every call; :meth:`WinogradConv2D.prepare` transforms the
``(O, 3, 3, C)`` filters once so repeated calls apply only the input transform,
batched matrix multiply, and inverse output transform in the same order as MLX.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mlx.core import array

    from medmlx_core.typing import MlxRuntime

# Rows are the interpolation points 0, +-1, +-2, +-1/2 and infinity.
WINOGRAD_TABLES = """
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

constant float WINOGRAD_INPUT[8][8] = {
    {1.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f},
    {0.00f, 1.00f, -1.00f, 0.50f, -0.50f, 2.00f, -2.00f, -1.00f},
    {-5.25f, 1.00f, 1.00f, 0.25f, 0.25f, 4.00f, 4.00f, 0.00f},
    {0.00f, -4.25f, 4.25f, -2.50f, 2.50f, -2.50f, 2.50f, 5.25f},
    {5.25f, -4.25f, -4.25f, -1.25f, -1.25f, -5.00f, -5.00f, 0.00f},
    {0.00f, 1.00f, -1.00f, 2.00f, -2.00f, 0.50f, -0.50f, -5.25f},
    {-1.00f, 1.00f, 1.00f, 1.00f, 1.00f, 1.00f, 1.00f, 0.00f},
    {0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 1.00f},
};
constant float WINOGRAD_OUTPUT[8][8] = {
    {1.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f},
    {1.00f, 1.00f, 1.00f, 1.00f, 1.00f, 1.00f, 0.00f, 0.00f},
    {1.00f, -1.00f, 1.00f, -1.00f, 1.00f, -1.00f, 0.00f, 0.00f},
    {1.00f, 2.00f, 4.00f, 8.00f, 16.00f, 32.00f, 0.00f, 0.00f},
    {1.00f, -2.00f, 4.00f, -8.00f, 16.00f, -32.00f, 0.00f, 0.00f},
    {1.00f, 0.50f, 0.25f, 0.125f, 0.0625f, 0.03125f, 0.00f, 0.00f},
    {1.00f, -0.50f, 0.25f, -0.125f, 0.0625f, -0.03125f, 0.00f, 0.00f},
    {0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 1.00f, 0.00f, 0.00f},
};
constant float WINOGRAD_FILTER[8][8] = {
    {1.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00},
    {-2.0 / 9.00, -2.0 / 9.00, -2.0 / 9.00, 0.00, 0.00, 0.00, 0.00, 0.00},
    {-2.0 / 9.00, 2.0 / 9.00, -2.0 / 9.00, 0.00, 0.00, 0.00, 0.00, 0.00},
    {1.0 / 90.0, 1.0 / 45.0, 2.0 / 45.0, 0.00, 0.00, 0.00, 0.00, 0.00},
    {1.0 / 90.0, -1.0 / 45.0, 2.0 / 45.0, 0.00, 0.00, 0.00, 0.00, 0.00},
    {32.0 / 45.0, 16.0 / 45.0, 8.0 / 45.0, 0.00, 0.00, 0.00, 0.00, 0.00},
    {32.0 / 45.0, -16.0 / 45.0, 8.0 / 45.0, 0.00, 0.00, 0.00, 0.00, 0.00},
    {0.00, 0.00, 1.00, 0.00, 0.00, 0.00, 0.00, 0.00},
};

"""

# A SIMD group of 32 lanes holds one 8x8 simdgroup_matrix; each lane owns the two
# neighboring elements (sm, sn) and (sm, sn + 1).
WINOGRAD_LANE_INDEX = """
    const ushort lane = thread_index_in_simdgroup;
    const ushort group = simdgroup_index_in_threadgroup;
    const short quad = lane / 4;
    const short sm = (quad & 4) + (lane / 2) % 4;
    const short sn = (quad & 2) * 2 + (lane % 2) * 2;
"""

# (O, 3, 3, C) filters to (64, C, O). One SIMD group transforms one output filter.
WINOGRAD_FILTER_SOURCE = (
    WINOGRAD_LANE_INDEX
    + """
    const int C = filters_shape[3];
    const int O = filters_shape[0];
    const size_t filter = (size_t)threadgroup_position_in_grid.x * 4 + group;
    simdgroup_matrix<float, 8, 8> G;
    G.thread_elements()[0] = WINOGRAD_FILTER[sm][sn];
    G.thread_elements()[1] = WINOGRAD_FILTER[sm][sn + 1];
    simdgroup_matrix<float, 8, 8> Gt;
    Gt.thread_elements()[0] = WINOGRAD_FILTER[sn][sm];
    Gt.thread_elements()[1] = WINOGRAD_FILTER[sn + 1][sm];
    const device T* taps = filters + filter * 9 * C;
    const size_t first = (size_t)(sm * 8 + sn) * C * O + filter;
    const size_t second = (size_t)(sm * 8 + sn + 1) * C * O + filter;
    for (int c = 0; c < C; ++c) {
        simdgroup_matrix<float, 8, 8> g;
        g.thread_elements()[0] = (sm < 3 && sn < 3) ? taps[(sm * 3 + sn) * C + c] : T(0);
        g.thread_elements()[1] =
            (sm < 3 && sn + 1 < 3) ? taps[(sm * 3 + sn + 1) * C + c] : T(0);
        simdgroup_matrix<float, 8, 8> transformed = (G * g) * Gt;
        out[first + (size_t)c * O] = static_cast<T>(transformed.thread_elements()[0]);
        out[second + (size_t)c * O] = static_cast<T>(transformed.thread_elements()[1]);
    }
"""
)

WINOGRAD_INPUT_SOURCE = (
    WINOGRAD_LANE_INDEX
    + """
    const int H = inp_shape[1];
    const int W = inp_shape[2];
    const int C = inp_shape[3];
    const uint3 tile = threadgroup_position_in_grid;
    const uint3 grid = threadgroups_per_grid;
    const size_t tiles = (size_t)grid.x * grid.y * grid.z;
    const size_t tile_index = ((size_t)tile.z * grid.y + tile.y) * grid.x + tile.x;
    simdgroup_matrix<float, 8, 8> B;
    B.thread_elements()[0] = WINOGRAD_INPUT[sm][sn];
    B.thread_elements()[1] = WINOGRAD_INPUT[sm][sn + 1];
    simdgroup_matrix<float, 8, 8> Bt;
    Bt.thread_elements()[0] = WINOGRAD_INPUT[sn][sm];
    Bt.thread_elements()[1] = WINOGRAD_INPUT[sn + 1][sm];
    const int kh = 4 * (group / 2);
    const int kw = 4 * (group % 2);
    const int y0 = 6 * (int)tile.y - 1 + kh;
    const int x0 = 6 * (int)tile.x - 1 + kw;
    const device T* image = inp + (size_t)tile.z * H * W * C;
    device T* first = out + ((size_t)(sm * 8 + sn) * tiles + tile_index) * C;
    device T* second = out + ((size_t)(sm * 8 + sn + 1) * tiles + tile_index) * C;
    threadgroup T shared[8][8][32];
    for (int base = 0; base < C; base += 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int h = 0; h < 4; ++h) {
            for (int w = 0; w < 4; ++w) {
                const int y = y0 + h;
                const int x = x0 + w;
                const bool inside = (uint)y < (uint)H && (uint)x < (uint)W;
                T value = T(0);
                if (inside) {
                    value = image[((size_t)y * W + x) * C + base + lane];
                }
                shared[kh + h][kw + w][lane] = value;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = group; c < 32; c += 4) {
            simdgroup_matrix<float, 8, 8> I;
            I.thread_elements()[0] = shared[sm][sn][c];
            I.thread_elements()[1] = shared[sm][sn + 1][c];
            simdgroup_matrix<float, 8, 8> transformed = (Bt * I) * B;
            first[base + c] = static_cast<T>(transformed.thread_elements()[0]);
            second[base + c] = static_cast<T>(transformed.thread_elements()[1]);
        }
    }
"""
)

WINOGRAD_OUTPUT_SOURCE = (
    WINOGRAD_LANE_INDEX
    + """
    const int H = image_shape[0];
    const int W = image_shape[1];
    const int O = products_shape[2];
    const uint3 tile = threadgroup_position_in_grid;
    const uint3 grid = threadgroups_per_grid;
    const size_t tiles = (size_t)grid.x * grid.y * grid.z;
    const size_t tile_index = ((size_t)tile.z * grid.y + tile.y) * grid.x + tile.x;
    simdgroup_matrix<float, 8, 8> A;
    A.thread_elements()[0] = WINOGRAD_OUTPUT[sm][sn];
    A.thread_elements()[1] = WINOGRAD_OUTPUT[sm][sn + 1];
    simdgroup_matrix<float, 8, 8> At;
    At.thread_elements()[0] = WINOGRAD_OUTPUT[sn][sm];
    At.thread_elements()[1] = WINOGRAD_OUTPUT[sn + 1][sm];
    const int kh = 3 * (group / 2);
    const int kw = 3 * (group % 2);
    const device T* first = products + ((size_t)(sm * 8 + sn) * tiles + tile_index) * O;
    const device T* second =
        products + ((size_t)(sm * 8 + sn + 1) * tiles + tile_index) * O;
    threadgroup T shared[6][6][32];
    for (int base = 0; base < O; base += 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = group; c < 32; c += 4) {
            simdgroup_matrix<float, 8, 8> M;
            M.thread_elements()[0] = first[base + c];
            M.thread_elements()[1] = second[base + c];
            simdgroup_matrix<float, 8, 8> restored = (At * (M * A));
            if (sm < 6 && sn < 6) {
                shared[sm][sn][c] = static_cast<T>(restored.thread_elements()[0]);
            }
            if (sm < 6 && sn + 1 < 6) {
                shared[sm][sn + 1][c] = static_cast<T>(restored.thread_elements()[1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int h = 0; h < 3; ++h) {
            for (int w = 0; w < 3; ++w) {
                const int y = 6 * (int)tile.y + kh + h;
                const int x = 6 * (int)tile.x + kw + w;
                if (y < H && x < W) {
                    const size_t offset =
                        (((size_t)tile.z * H + y) * W + x) * O + base + lane;
                    out[offset] = shared[kh + h][kw + w][lane];
                }
            }
        }
    }
"""
)


def uses_winograd(batch: int, height: int, width: int, c_in: int, c_out: int) -> bool:
    """Return whether MLX 0.32 and 0.33 run this 3x3, stride-1 convolution through Winograd.

    Applies MLX's size and channel tests and reads its ``MLX_CONV_WINOGRAD``
    switch through ``mx.config``, as MLX does. It does not model MLX's memory
    check, which also skips Winograd when one image's transformed tiles do not
    fit in three quarters of the GPU working set.
    """
    import mlx.core as mx

    return (
        batch * height * width >= 4096
        and c_in + c_out >= 256
        and c_in % 32 == 0
        and c_out % 32 == 0
        and mx.config.get("MLX_CONV_WINOGRAD", 1) != 0
    )


class WinogradConv2D:
    """3x3, stride-1, zero-padded convolution on channel-last float16 or float32 arrays."""

    def __init__(self, mx: MlxRuntime) -> None:
        self._mx = mx
        self._filter_kernel = mx.fast.metal_kernel(
            name="medmlx_winograd_filter_transform",
            input_names=["filters"],
            output_names=["out"],
            source=WINOGRAD_FILTER_SOURCE,
            header=WINOGRAD_TABLES,
        )
        self._input_kernel = mx.fast.metal_kernel(
            name="medmlx_winograd_input_transform",
            input_names=["inp"],
            output_names=["out"],
            source=WINOGRAD_INPUT_SOURCE,
            header=WINOGRAD_TABLES,
        )
        self._output_kernel = mx.fast.metal_kernel(
            name="medmlx_winograd_output_transform",
            input_names=["products", "image_shape"],
            output_names=["out"],
            source=WINOGRAD_OUTPUT_SOURCE,
            header=WINOGRAD_TABLES,
        )

    def prepare(self, filters: array) -> array:
        """Transform ``(O, 3, 3, C)`` filters to the ``(64, C, O)`` layout of :meth:`__call__`.

        ``O`` must be a multiple of four. Evaluate once and reuse across volumes/planes.
        """
        if filters.ndim != 4:
            raise ValueError(f"Winograd filters must be 4D (O, 3, 3, C), got {filters.shape}")
        c_out, kh, kw, c_in = (int(size) for size in filters.shape)
        if kh != 3 or kw != 3:
            raise ValueError(f"Winograd filters require 3x3 spatial extent, got ({kh}, {kw})")
        if c_out <= 0 or c_in <= 0 or c_out % 4 != 0:
            raise ValueError(
                f"Winograd filters require positive channels with c_out % 4 == 0, "
                f"got {filters.shape}"
            )
        if filters.dtype not in (self._mx.float16, self._mx.float32):
            raise ValueError(f"Winograd requires float16 or float32 filters, got {filters.dtype}")
        return self._filter_kernel(
            inputs=[filters],
            template=[("T", filters.dtype)],
            grid=(32 * (c_out // 4), 4, 1),
            threadgroup=(32, 4, 1),
            output_shapes=[(64, c_in, c_out)],
            output_dtypes=[filters.dtype],
        )[0]

    def __call__(self, x: array, prepared: array) -> array:
        """Convolve ``(N, H, W, C)`` with prepared filters and return ``(N, H, W, O)``.

        Both arrays share one floating dtype and ``C`` and ``O`` are multiples of 32.
        """
        if x.ndim != 4:
            raise ValueError(f"Winograd input must be 4D (N, H, W, C), got {x.shape}")
        batch, height, width, c_in = (int(size) for size in x.shape)
        if batch <= 0 or height <= 0 or width <= 0 or c_in <= 0 or c_in % 32 != 0:
            raise ValueError(
                f"Winograd input requires positive extents and C % 32 == 0, got {x.shape}"
            )
        if prepared.ndim != 3:
            raise ValueError(
                f"Winograd prepared filters must be 3D (64, C, O), got {prepared.shape}"
            )
        tiles, prep_c_in, prep_c_out = (int(size) for size in prepared.shape)
        if tiles != 64 or prep_c_in != c_in or prep_c_out <= 0 or prep_c_out % 32 != 0:
            raise ValueError(
                f"Winograd prepared filters must have shape (64, {c_in}, O) with O % 32 == 0, "
                f"got {prepared.shape}"
            )
        if x.dtype not in (self._mx.float16, self._mx.float32) or x.dtype != prepared.dtype:
            raise ValueError(
                f"Winograd requires matching float16/float32 dtypes, "
                f"got {x.dtype} and {prepared.dtype}"
            )
        tiles_h = -(-height // 6)
        tiles_w = -(-width // 6)
        grid = (32 * tiles_w, 2 * tiles_h, 2 * batch)
        threadgroup = (32, 2, 2)
        encoded = self._input_kernel(
            inputs=[x],
            template=[("T", x.dtype)],
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[(64, batch * tiles_h * tiles_w, c_in)],
            output_dtypes=[x.dtype],
        )[0]
        products = self._mx.matmul(encoded, prepared)
        image_shape = self._mx.array([height, width], dtype=self._mx.int32)
        return self._output_kernel(
            inputs=[products, image_shape],
            template=[("T", x.dtype)],
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[(batch, height, width, int(prepared.shape[2]))],
            output_dtypes=[x.dtype],
        )[0]


@lru_cache(maxsize=4)
def winograd_conv2d(mx: MlxRuntime) -> WinogradConv2D:
    """Return a cached :class:`WinogradConv2D` instance bound to ``mx``."""
    return WinogradConv2D(mx)

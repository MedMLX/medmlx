"""Typed MLX boundaries without importing the optional runtime at package import.

Each protocol states the parts of one MLX namespace that MedMLX code calls, with the
installed stubs' parameter names, defaults and overloads. Where the stubs are wrong or
incomplete (``eval`` and ``async_eval`` arguments, ``load`` and ``save_safetensors``
results, ``fast.metal_kernel``, ``array`` from NumPy, ``array.at``, ``split``, ``roll``),
the protocol states the behavior the runtime has. :func:`medmlx_core.runtime.import_mlx`
returns :class:`MlxRuntime`; other modules can also obtain a protocol with ``cast``,
for example ``cast(NeuralRuntime, nn)``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Literal, Protocol, overload

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from mlx.core import (
        Device,
        DeviceType,
        Dtype,
        Stream,
        StreamContext,
        StreamOrDevice,
        ThreadLocalStream,
        array,
    )

type HostArray = NDArray[np.generic]
type Scalar = int | float | bool | complex
type ArrayInput = Scalar | array | HostArray | Sequence[ArrayInput]
type ArrayOperand = Scalar | array
type Tree[T] = T | Sequence[Tree[T]] | Mapping[str, Tree[T]]
type ArrayTree = Tree[array]


class ArrayConstructor(Protocol):
    """Callable that constructs an MLX array from host data, as ``mx.array`` does."""

    def __call__(self, val: ArrayInput, /, dtype: Dtype | None = None) -> array: ...


ArrayFactory = ArrayConstructor


class ArrayEvaluator(Protocol):
    """Callable that materializes lazy arrays on the compute device."""

    def __call__(self, *args: ArrayTree) -> None: ...


class MetalKernel(Protocol):
    """Callable returned by ``mx.fast.metal_kernel``; ``grid`` counts threads, not groups."""

    def __call__(
        self,
        *,
        inputs: Sequence[ArrayOperand],
        output_shapes: Sequence[Sequence[int]],
        output_dtypes: Sequence[Dtype],
        grid: tuple[int, int, int],
        threadgroup: tuple[int, int, int],
        template: Sequence[tuple[str, Dtype | int | bool]] | None = None,
        init_value: float | None = None,
        verbose: bool = False,
        stream: StreamOrDevice = None,
    ) -> list[array]: ...


class ArrayLayer(Protocol):
    """Callable that maps one MLX array to another, such as an activation or a pooling layer."""

    def __call__(self, x: array, /) -> array: ...


class IndexedUpdate(Protocol):
    """The scatter operations of ``array.at[indices]``; each returns a new array."""

    def add(self, value: ArrayOperand | HostArray) -> array: ...
    def subtract(self, value: ArrayOperand | HostArray) -> array: ...
    def multiply(self, value: ArrayOperand | HostArray) -> array: ...
    def divide(self, value: ArrayOperand | HostArray) -> array: ...
    def maximum(self, value: ArrayOperand | HostArray) -> array: ...
    def minimum(self, value: ArrayOperand | HostArray) -> array: ...


class IndexedUpdates(Protocol):
    """The object ``array.at``; indexing it selects the elements an update applies to."""

    def __getitem__(self, indices: object, /) -> IndexedUpdate: ...


class MetalRuntime(Protocol):
    """The part of ``mx.metal`` used to check backend availability and captures."""

    def is_available(self) -> bool: ...
    def start_capture(self, path: str, /) -> None: ...
    def stop_capture(self) -> None: ...


class RandomRuntime(Protocol):
    """The part of ``mx.random`` used for seeded sampling."""

    def key(self, seed: int) -> array: ...
    def seed(self, seed: int) -> None: ...
    def uniform(
        self,
        low: Scalar | array = 0,
        high: Scalar | array = 1,
        shape: Sequence[int] = [],
        dtype: Dtype | None = ...,
        key: array | None = None,
        stream: StreamOrDevice = None,
    ) -> array: ...

    def normal(
        self,
        shape: Sequence[int] = [],
        dtype: Dtype | None = ...,
        loc: Scalar | array | None = None,
        scale: Scalar | array | None = None,
        key: array | None = None,
        stream: StreamOrDevice = None,
    ) -> array: ...


class FastRuntime(Protocol):
    """The part of ``mx.fast`` used by MedMLX code."""

    def layer_norm(
        self,
        x: array,
        weight: array | None,
        bias: array | None,
        eps: float,
        *,
        stream: StreamOrDevice = None,
    ) -> array: ...

    def scaled_dot_product_attention(
        self,
        q: array,
        k: array,
        v: array,
        *,
        scale: float,
        mask: str | array | None = None,
        sinks: array | None = None,
        force_fused: bool = False,
        stream: StreamOrDevice = None,
    ) -> array: ...

    def metal_kernel(
        self,
        name: str,
        input_names: Sequence[str],
        output_names: Sequence[str],
        source: str,
        header: str = "",
        ensure_row_contiguous: bool = True,
        atomic_outputs: bool = False,
        compile_options: Mapping[str, str] | None = None,
    ) -> MetalKernel: ...


class NeuralRuntime(Protocol):
    """The part of ``mlx.nn`` used at inference: pooling and activation functions.

    The layer classes (``Module``, ``Conv3d`` and others) stay with the runtime that
    subclasses them: core ships no stubs for ``mlx.nn``.
    """

    def MaxPool2d(
        self,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] | None = None,
        padding: int | tuple[int, int] | None = 0,
    ) -> ArrayLayer: ...

    def MaxPool3d(
        self,
        kernel_size: int | tuple[int, int, int],
        stride: int | tuple[int, int, int] | None = None,
        padding: int | tuple[int, int, int] | None = 0,
    ) -> ArrayLayer: ...

    def relu(self, x: array) -> array: ...
    def leaky_relu(self, x: array, negative_slope: float = 0.01) -> array: ...
    def gelu(self, x: array) -> array: ...
    def elu(self, x: array, alpha: float = 1.0) -> array: ...
    def silu(self, x: array) -> array: ...


class UtilsRuntime(Protocol):
    """The part of ``mlx.utils`` that flattens and rebuilds parameter trees."""

    @overload
    def tree_flatten[T](
        self,
        tree: Tree[T],
        prefix: str = "",
        is_leaf: Callable[[object], bool] | None = None,
        destination: None = None,
    ) -> list[tuple[str, T]]: ...

    @overload
    def tree_flatten[T](
        self,
        tree: Tree[T],
        prefix: str,
        is_leaf: Callable[[object], bool] | None,
        destination: dict[str, T],
    ) -> dict[str, T]: ...

    def tree_unflatten[T](self, tree: list[tuple[str, T]] | dict[str, T]) -> Tree[T]: ...
    def tree_map_with_path[T, R](
        self,
        fn: Callable[..., R],
        tree: Tree[T],
        *rest: Tree[T],
        is_leaf: Callable[[object], bool] | None = None,
        path: str | None = None,
    ) -> Tree[R]: ...


class MlxRuntime(Protocol):
    """The part of ``mlx.core`` used by MedMLX code, so modules take an injected ``mx``."""

    @property
    def __version__(self) -> str: ...

    @property
    def __file__(self) -> str: ...

    @property
    def array(self) -> ArrayConstructor: ...

    def asarray(
        self, a: ArrayInput, dtype: Dtype | None = None, *, copy: bool | None = None,
    ) -> array: ...

    @property
    def float32(self) -> Dtype: ...

    @property
    def float16(self) -> Dtype: ...

    @property
    def bfloat16(self) -> Dtype: ...

    @property
    def complex64(self) -> Dtype: ...

    @property
    def int32(self) -> Dtype: ...

    @property
    def int64(self) -> Dtype: ...

    @property
    def uint16(self) -> Dtype: ...

    @property
    def uint32(self) -> Dtype: ...

    @property
    def bool_(self) -> Dtype: ...

    @property
    def gpu(self) -> DeviceType: ...

    @property
    def fast(self) -> FastRuntime: ...

    @property
    def metal(self) -> MetalRuntime: ...

    @property
    def random(self) -> RandomRuntime: ...
    def eval(self, *args: ArrayTree) -> None: ...
    def async_eval(self, *args: ArrayTree) -> None: ...
    def synchronize(self, stream: StreamOrDevice = None) -> None: ...
    def stream(self, s: Stream | ThreadLocalStream | Device | DeviceType) -> StreamContext: ...
    def new_thread_local_stream(self, device: Device | DeviceType) -> ThreadLocalStream: ...
    def compile[**P, R](
        self,
        fun: Callable[P, R],
        inputs: object | None = None,
        outputs: object | None = None,
        shapeless: bool = False,
    ) -> Callable[P, R]: ...

    @overload
    def load(
        self,
        file: str | Path | BinaryIO,
        /,
        format: Literal["safetensors"],
        return_metadata: Literal[False] = False,
        *,
        stream: StreamOrDevice = None,
    ) -> dict[str, array]: ...

    @overload
    def load(
        self,
        file: str | Path | BinaryIO,
        /,
        format: Literal["safetensors"],
        return_metadata: Literal[True],
        *,
        stream: StreamOrDevice = None,
    ) -> tuple[dict[str, array], dict[str, str]]: ...

    @overload
    def load(
        self,
        file: str | Path | BinaryIO,
        /,
        format: str | None = None,
        return_metadata: bool = False,
        *,
        stream: StreamOrDevice = None,
    ) -> array | dict[str, array] | tuple[dict[str, array], dict[str, str]]: ...

    def save_safetensors(
        self,
        file: str | Path | BinaryIO,
        arrays: dict[str, array],
        metadata: dict[str, str] | None = None,
    ) -> None: ...

    def reset_peak_memory(self) -> None: ...
    def get_peak_memory(self) -> int: ...
    def get_active_memory(self) -> int: ...
    def get_cache_memory(self) -> int: ...
    def get_memory_limit(self) -> int: ...
    def set_memory_limit(self, limit: int) -> int: ...
    def set_cache_limit(self, limit: int) -> int: ...
    def clear_cache(self) -> None: ...
    def device_info(self, d: Device | DeviceType | None = None) -> dict[str, str | int]: ...
    def default_device(self) -> Device: ...
    def set_default_device(self, device: Device | DeviceType) -> None: ...
    def reshape(self, a: array, /, shape: Sequence[int], *, stream: StreamOrDevice = None) -> array:
        ...

    def abs(self, a: array, /, *, stream: StreamOrDevice = None) -> array: ...
    def cos(self, a: array, /, *, stream: StreamOrDevice = None) -> array: ...
    def sin(self, a: array, /, *, stream: StreamOrDevice = None) -> array: ...
    def exp(self, a: array, /, *, stream: StreamOrDevice = None) -> array: ...
    def expm1(self, a: array, /, *, stream: StreamOrDevice = None) -> array: ...
    def log(self, a: array, /, *, stream: StreamOrDevice = None) -> array: ...
    def log1p(self, a: array, /, *, stream: StreamOrDevice = None) -> array: ...
    def erf(self, a: array, /, *, stream: StreamOrDevice = None) -> array: ...
    def reciprocal(self, a: array, /, *, stream: StreamOrDevice = None) -> array: ...
    def rsqrt(self, a: array, /, *, stream: StreamOrDevice = None) -> array: ...
    def sqrt(self, a: array, /, *, stream: StreamOrDevice = None) -> array: ...
    def square(self, a: array, /, *, stream: StreamOrDevice = None) -> array: ...
    def sigmoid(self, a: array, /, *, stream: StreamOrDevice = None) -> array: ...
    def floor(self, a: array, /, *, stream: StreamOrDevice = None) -> array: ...
    def ceil(self, a: array, /, *, stream: StreamOrDevice = None) -> array: ...
    def isfinite(self, a: array, stream: StreamOrDevice = None) -> array: ...
    def softmax(
        self,
        a: array,
        /,
        axis: int | Sequence[int] | None = None,
        *,
        precise: bool = False,
        stream: StreamOrDevice = None,
    ) -> array: ...

    @overload
    def arange(
        self,
        start: int | float,
        stop: int | float | None,
        step: int | float | None,
        dtype: Dtype | None = None,
        *,
        stream: StreamOrDevice = None,
    ) -> array: ...

    @overload
    def arange(
        self,
        stop: int | float,
        step: int | float | None = None,
        dtype: Dtype | None = None,
        *,
        stream: StreamOrDevice = None,
    ) -> array: ...

    def take(
        self,
        a: array,
        /,
        indices: int | array,
        axis: int | None = None,
        *,
        stream: StreamOrDevice = None,
    ) -> array: ...

    def zeros(
        self,
        shape: int | Sequence[int],
        dtype: Dtype | None = ...,
        *,
        stream: StreamOrDevice = None,
    ) -> array: ...

    def ones(
        self,
        shape: int | Sequence[int],
        dtype: Dtype | None = ...,
        *,
        stream: StreamOrDevice = None,
    ) -> array: ...

    def zeros_like(
        self, a: array, /, dtype: Dtype | None = None, *, stream: StreamOrDevice = None
    ) -> array: ...

    def ones_like(
        self, a: array, /, dtype: Dtype | None = None, *, stream: StreamOrDevice = None
    ) -> array: ...

    def full(
        self,
        shape: int | Sequence[int],
        vals: ArrayOperand,
        dtype: Dtype | None = None,
        *,
        stream: StreamOrDevice = None,
    ) -> array: ...

    def eye(
        self,
        n: int,
        m: int | None = None,
        k: int = 0,
        dtype: Dtype | None = ...,
        *,
        stream: StreamOrDevice = None,
    ) -> array: ...

    def minimum(
        self, a: ArrayOperand, b: ArrayOperand, /, *, stream: StreamOrDevice = None
    ) -> array: ...

    def maximum(
        self, a: ArrayOperand, b: ArrayOperand, /, *, stream: StreamOrDevice = None
    ) -> array: ...

    def clip(
        self,
        a: array,
        /,
        a_min: ArrayOperand | None,
        a_max: ArrayOperand | None,
        *,
        stream: StreamOrDevice = None,
    ) -> array: ...

    def bitwise_and(self, a: ArrayOperand, b: ArrayOperand, stream: StreamOrDevice = None) -> array:
        ...

    def left_shift(self, a: ArrayOperand, b: ArrayOperand, stream: StreamOrDevice = None) -> array:
        ...

    def logical_or(self, a: array, b: array, /, *, stream: StreamOrDevice = None) -> array: ...
    def logical_not(self, a: array, /, *, stream: StreamOrDevice = None) -> array: ...
    def where(
        self,
        condition: ArrayOperand,
        x: ArrayOperand,
        y: ArrayOperand,
        /,
        *,
        stream: StreamOrDevice = None,
    ) -> array: ...

    def matmul(self, a: array, b: array, /, *, stream: StreamOrDevice = None) -> array: ...
    def addmm(
        self,
        c: array,
        a: array,
        b: array,
        /,
        alpha: float = 1.0,
        beta: float = 1.0,
        *,
        stream: StreamOrDevice = None,
    ) -> array: ...

    def all(
        self,
        a: array,
        /,
        axis: int | Sequence[int] | None = None,
        keepdims: bool = False,
        *,
        stream: StreamOrDevice = None,
    ) -> array: ...

    def any(
        self,
        a: array,
        /,
        axis: int | Sequence[int] | None = None,
        keepdims: bool = False,
        *,
        stream: StreamOrDevice = None,
    ) -> array: ...

    def sum(
        self,
        a: array,
        /,
        axis: int | Sequence[int] | None = None,
        keepdims: bool = False,
        *,
        stream: StreamOrDevice = None,
    ) -> array: ...

    def min(
        self,
        a: array,
        /,
        axis: int | Sequence[int] | None = None,
        keepdims: bool = False,
        *,
        stream: StreamOrDevice = None,
    ) -> array: ...

    def max(
        self,
        a: array,
        /,
        axis: int | Sequence[int] | None = None,
        keepdims: bool = False,
        *,
        stream: StreamOrDevice = None,
    ) -> array: ...

    def argmax(
        self,
        a: array,
        /,
        axis: int | None = None,
        keepdims: bool = False,
        *,
        stream: StreamOrDevice = None,
    ) -> array: ...

    def argmin(
        self,
        a: array,
        /,
        axis: int | None = None,
        keepdims: bool = False,
        *,
        stream: StreamOrDevice = None,
    ) -> array: ...

    def mean(
        self,
        a: array,
        /,
        axis: int | Sequence[int] | None = None,
        keepdims: bool = False,
        *,
        stream: StreamOrDevice = None,
    ) -> array: ...

    def var(
        self,
        a: array,
        /,
        axis: int | Sequence[int] | None = None,
        keepdims: bool = False,
        ddof: int = 0,
        *,
        stream: StreamOrDevice = None,
    ) -> array: ...

    def swapaxes(
        self, a: array, /, axis1: int, axis2: int, *, stream: StreamOrDevice = None
    ) -> array: ...

    def moveaxis(
        self, a: array, /, source: int, destination: int, *, stream: StreamOrDevice = None
    ) -> array: ...

    def transpose(
        self,
        a: array,
        /,
        axes: Sequence[int] | None = None,
        *,
        stream: StreamOrDevice = None,
    ) -> array: ...

    def squeeze(
        self,
        a: array,
        /,
        axis: int | Sequence[int] | None = None,
        *,
        stream: StreamOrDevice = None,
    ) -> array: ...

    def expand_dims(
        self, a: array, /, axis: int | Sequence[int], *, stream: StreamOrDevice = None
    ) -> array: ...

    def broadcast_to(
        self, a: ArrayOperand, /, shape: Sequence[int], *, stream: StreamOrDevice = None
    ) -> array: ...

    def tile(
        self, a: array, reps: int | Sequence[int], /, *, stream: StreamOrDevice = None
    ) -> array: ...

    def flip(
        self,
        a: array,
        /,
        axis: int | Sequence[int] | None = None,
        *,
        stream: StreamOrDevice = None,
    ) -> array: ...

    def roll(
        self,
        a: array,
        shift: int | Sequence[int],
        axis: int | Sequence[int] | None = None,
        /,
        *,
        stream: StreamOrDevice = None,
    ) -> array: ...

    def contiguous(
        self, a: array, /, allow_col_major: bool = False, *, stream: StreamOrDevice = None
    ) -> array: ...

    def concatenate(
        self, arrays: Sequence[array], axis: int | None = 0, *, stream: StreamOrDevice = None
    ) -> array: ...

    def stack(
        self, arrays: Sequence[array], axis: int | None = 0, *, stream: StreamOrDevice = None
    ) -> array: ...

    def split(
        self,
        a: array,
        /,
        indices_or_sections: int | Sequence[int],
        axis: int = 0,
        *,
        stream: StreamOrDevice = None,
    ) -> list[array]: ...

    def meshgrid(
        self,
        *arrays: array,
        sparse: bool | None = False,
        indexing: str | None = "xy",
        stream: StreamOrDevice = None,
    ) -> tuple[array, ...]: ...

    def repeat(
        self,
        array: array,
        repeats: int,
        axis: int | None = None,
        *,
        stream: StreamOrDevice = None,
    ) -> array: ...

    def slice_update(
        self,
        a: array,
        update: array,
        start_indices: array,
        axes: Sequence[int],
        *,
        stream: StreamOrDevice = None,
    ) -> array: ...

    def pad(
        self,
        a: array,
        pad_width: int | tuple[int] | tuple[int, int] | list[tuple[int, int]],
        mode: Literal["constant", "edge", "reflect", "symmetric"] = "constant",
        constant_values: ArrayOperand = 0,
        *,
        stream: StreamOrDevice = None,
    ) -> array: ...

    def conv1d(
        self,
        input: array,
        weight: array,
        /,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        *,
        stream: StreamOrDevice = None,
    ) -> array: ...

    def conv2d(
        self,
        input: array,
        weight: array,
        /,
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        dilation: int | tuple[int, int] = 1,
        groups: int = 1,
        *,
        stream: StreamOrDevice = None,
    ) -> array: ...

    def conv3d(
        self,
        input: array,
        weight: array,
        /,
        stride: int | tuple[int, int, int] = 1,
        padding: int | tuple[int, int, int] = 0,
        dilation: int | tuple[int, int, int] = 1,
        groups: int = 1,
        *,
        stream: StreamOrDevice = None,
    ) -> array: ...

    def conv_transpose2d(
        self,
        input: array,
        weight: array,
        /,
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        dilation: int | tuple[int, int] = 1,
        output_padding: int | tuple[int, int] = 0,
        groups: int = 1,
        *,
        stream: StreamOrDevice = None,
    ) -> array: ...

    def conv_transpose3d(
        self,
        input: array,
        weight: array,
        /,
        stride: int | tuple[int, int, int] = 1,
        padding: int | tuple[int, int, int] = 0,
        dilation: int | tuple[int, int, int] = 1,
        output_padding: int | tuple[int, int, int] = 0,
        groups: int = 1,
        *,
        stream: StreamOrDevice = None,
    ) -> array: ...

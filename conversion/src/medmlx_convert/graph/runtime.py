"""Standalone Metal inference from converted graph and Safetensors.

This module imports neither Torch nor Core ML/Core AI. Inputs and outputs are
flat ordered tensors with the source axes/dtypes. Host transfers belong to the
caller. Runtime operations use MLX Metal explicitly, with no CPU fallback.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import cast

import mlx.core as mx

from medmlx_convert.graph._mlx import invoke
from medmlx_convert.graph.codec import loads
from medmlx_convert.graph.operators import Result, execute
from medmlx_convert.graph.schema import DType, Graph, Ref, Role, Tensor, Value, references

DEFAULT_MAX_TENSOR_BYTES = 1 << 30
_MLX_TO_DTYPE = {mx.float32: DType.FLOAT32, mx.int32: DType.INT32, mx.bool_: DType.BOOL}
_DTYPE_BYTES = {DType.FLOAT32: 4, DType.INT32: 4, DType.BOOL: 1}


def _resolve(value: Value, values: dict[str, Result]) -> Result:
    if isinstance(value, Ref):
        return values[value.id]
    if isinstance(value, tuple):
        return tuple(_resolve(child, values) for child in value)
    return value


def _check(value: mx.array, spec: Tensor) -> None:
    dtype = _MLX_TO_DTYPE.get(value.dtype)
    if tuple(value.shape) != spec.shape or dtype != spec.dtype:
        raise ValueError(f"{spec.source_name}: expected {spec.shape}/{spec.dtype}, "
                         f"got {value.shape}/{value.dtype}")


def _validated_budget(max_tensor_bytes: int) -> int:
    if type(max_tensor_bytes) is not int or max_tensor_bytes < 1:
        raise ValueError("max_tensor_bytes must be a positive integer")
    return max_tensor_bytes


def _shape_bytes(name: str, shape: tuple[int, ...], dtype: DType,
                 max_tensor_bytes: int) -> int:
    item_size = _DTYPE_BYTES[dtype]
    max_elements = max_tensor_bytes // item_size
    elements = math.prod(shape)
    if any(size > max_elements for size in shape) or elements > max_elements:
        raise ValueError(f"{name}: tensor exceeds max_tensor_bytes={max_tensor_bytes}")
    return elements * item_size


def _check_graph_tensors(graph: Graph, max_tensor_bytes: int) -> None:
    for spec in graph.tensors:
        _shape_bytes(spec.source_name, spec.shape, spec.dtype, max_tensor_bytes)


def _check_result_size(name: str, value: Result, max_tensor_bytes: int) -> int:
    if isinstance(value, mx.array):
        dtype = _MLX_TO_DTYPE.get(value.dtype)
        if dtype is None:
            raise ValueError(f"{name}: unsupported tensor dtype {value.dtype}")
        return _shape_bytes(name, tuple(value.shape), dtype, max_tensor_bytes)
    if isinstance(value, tuple):
        size = sum(_check_result_size(f"{name}[{index}]", child, max_tensor_bytes)
                   for index, child in enumerate(value))
        if size > max_tensor_bytes:
            raise ValueError(f"{name}: tensor results exceed max_tensor_bytes={max_tensor_bytes}")
        return size
    return 0


def _release_plan(graph: Graph) -> tuple[tuple[str, ...], ...]:
    """Group values by their last consumer, keeping graph outputs until evaluation."""
    needed_later = {ref.id for ref in graph.outputs}
    releases: list[tuple[str, ...]] = []
    for call in reversed(graph.calls):
        # An unused result can be released at its producing call.
        current = {call.id}
        current.update(ref for arg in call.arguments for ref in references(arg.value))
        releases.append(tuple(current - needed_later))
        needed_later.update(current)
    return tuple(reversed(releases))


class Session:
    """Executable graph with session-owned weights and call-local live intermediates."""

    def __init__(self, graph: Graph, weights: dict[str, mx.array], *,
                 max_tensor_bytes: int = DEFAULT_MAX_TENSOR_BYTES) -> None:
        """Bind weights to a graph and check them against the declared tensors.

        Args:
            graph: Validated graph.
            weights: Tensor id to array for every non-input tensor, with the
                declared shape and dtype.
            max_tensor_bytes: Maximum bytes allowed for any declared tensor or
                operation result. Increase only when the caller's resource policy
                permits a larger trusted graph.

        Raises:
            RuntimeError: Metal is unavailable.
            ValueError: The keys differ from the graph's non-input tensors, or an
                array's shape or dtype differs from its declaration.
        """
        max_tensor_bytes = _validated_budget(max_tensor_bytes)
        _check_graph_tensors(graph, max_tensor_bytes)
        if not mx.metal.is_available():
            raise RuntimeError("Native MLX conversion requires Metal; no CPU fallback")
        specs = tuple(tensor for tensor in graph.tensors if tensor.role != Role.INPUT)
        if set(weights) != {spec.id for spec in specs}:
            raise ValueError("Converted tensor keys differ from graph state")
        for spec in specs:
            _check(weights[spec.id], spec)
        self.graph = graph
        self._weights = dict(weights)
        self.inputs = tuple(tensor for tensor in graph.tensors if tensor.role == Role.INPUT)
        self._releases = _release_plan(graph)
        self._max_tensor_bytes = max_tensor_bytes

    @classmethod
    def load(cls, folder: Path, *,
             max_tensor_bytes: int = DEFAULT_MAX_TENSOR_BYTES) -> Session:
        """Load ``graph.json`` and ``weights.safetensors`` from ``folder``.

        The weights file is keyed by tensor id. The schema, keys, shapes and dtypes
        are checked strictly, and no source code is executed.

        Args:
            folder: Directory containing the graph and Safetensors files.
            max_tensor_bytes: Maximum bytes allowed for any declared tensor or
                operation result.

        Raises:
            FileNotFoundError: A file is missing.
            RuntimeError: Metal is unavailable.
            ValueError: The graph or weights fail validation.
        """
        max_tensor_bytes = _validated_budget(max_tensor_bytes)
        graph = loads((folder / "graph.json").read_text())
        _check_graph_tensors(graph, max_tensor_bytes)
        # File loading has no Metal implementation; materialize host storage
        # before scheduling model arithmetic on the explicitly selected GPU.
        weights = mx.load(folder / "weights.safetensors", stream=mx.cpu)
        if not isinstance(weights, dict):
            raise ValueError("Safetensors must contain named arrays")
        session = cls(graph, weights, max_tensor_bytes=max_tensor_bytes)
        invoke(mx, "eval", *weights.values())
        return session

    def __call__(self, *inputs: mx.array) -> tuple[mx.array, ...]:
        """Run the graph on Metal and return its flat outputs, evaluated.

        Inputs are positional, in the graph's input order, and must match the
        declared shape and dtype exactly.

        Raises:
            ValueError: The input count, shape or dtype differs from the graph's
                declaration, or an output is not a tensor.
        """
        if len(inputs) != len(self.inputs):
            raise ValueError(f"Expected {len(self.inputs)} input tensors, got {len(inputs)}")
        values: dict[str, Result] = dict(self._weights)
        for value, spec in zip(inputs, self.inputs, strict=True):
            _check(value, spec)
            _check_result_size(spec.source_name, value, self._max_tensor_bytes)
            values[spec.id] = value
        with mx.stream(mx.gpu):
            for call, releases in zip(self.graph.calls, self._releases, strict=True):
                result = execute(
                    call.op, {arg.name: _resolve(arg.value, values) for arg in call.arguments},
                    max_tensor_bytes=self._max_tensor_bytes)
                _check_result_size(call.id, result, self._max_tensor_bytes)
                values[call.id] = result
                # MLX owns lazy dependencies. Drop Python ownership at the final
                # graph consumer so evaluation can reclaim or donate their buffers.
                for ref in releases:
                    del values[ref]
            outputs = tuple(values[ref.id] for ref in self.graph.outputs)
            values.clear()
            if not all(isinstance(value, mx.array) for value in outputs):
                raise ValueError("Graph produced a non-tensor output")
            invoke(mx, "eval", *outputs)
        return cast(tuple[mx.array, ...], outputs)

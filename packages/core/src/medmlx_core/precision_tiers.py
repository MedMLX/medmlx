"""Shared precision tier checks and cast utilities across vision/multimodal MLX runtimes."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
from typing import TYPE_CHECKING, Literal, Protocol, cast

from medmlx_core.errors import InvalidInputError
from medmlx_core.runtime import import_mlx, request_tf32, require_tf32
from medmlx_core.typing import MlxRuntime

if TYPE_CHECKING:
    from mlx.core import array as Array

type Precision = Literal["source-fp32", "tf32", "fast-bf16"]
PRECISIONS: tuple[Precision, ...] = ("source-fp32", "tf32", "fast-bf16")

_DEFAULT_FP32_ERROR = (
    "Full FP32 requires launching Python with MLX_ENABLE_TF32=0; "
    "set it before starting the process (make test sets it automatically)"
)


def parse_precision(value: object) -> Precision:
    """Validate an explicit execution precision tier."""
    for option in PRECISIONS:
        if value == option:
            return option
    raise InvalidInputError(
        f"precision must be 'source-fp32', 'tf32', or 'fast-bf16'; got {value!r}"
    )


def reduced_float32_matmul(mx: MlxRuntime | None = None) -> bool:
    """Whether float32 matmuls currently run in reduced TF32 precision."""
    runtime = cast(MlxRuntime, import_mlx()) if mx is None else mx
    value = runtime.full((2, 2), 1.0 + 2.0**-15, dtype=runtime.float32)
    product = runtime.matmul(value, runtime.ones((2, 2), dtype=runtime.float32))
    return product[0, 0].item() != 2.0 + 2.0**-14


def request_precision(precision: Precision) -> None:
    """Request MLX TF32 float32 products when ``precision`` is ``"tf32"``."""
    parse_precision(precision)
    if precision == "tf32":
        request_tf32(True)


def check_matmul_precision(precision: Precision, mx: MlxRuntime | None = None) -> None:
    """Require the process-wide float32 product mode to match ``precision``."""
    parse_precision(precision)
    if precision == "tf32":
        require_tf32()
        return
    if reduced_float32_matmul(mx):
        raise InvalidInputError(
            f"precision={precision!r} requires full float32 products, but this process "
            "runs them in TF32 (MLX_ENABLE_TF32=1). Pass precision='tf32', or "
            "start a new process without MLX_ENABLE_TF32=1."
        )


def require_runtime(
    precision: Precision = "source-fp32",
    *,
    mx: MlxRuntime | None = None,
    metal_error: str = "Execution requires MLX on Metal; no CPU fallback is supported",
    fp32_error: str = _DEFAULT_FP32_ERROR,
) -> None:
    """Verify Metal availability and process-wide float32/TF32 precision state."""
    runtime = cast(MlxRuntime, import_mlx()) if mx is None else mx
    if not runtime.metal.is_available():
        raise RuntimeError(metal_error)
    parsed = parse_precision(precision)
    if parsed == "tf32":
        request_tf32(True)
        require_tf32()
        return
    if parsed == "source-fp32" and os.environ.get("MLX_ENABLE_TF32") != "0":
        raise RuntimeError(fp32_error)
    check_matmul_precision(parsed, runtime)


def cast_visual_input(
    images: Array, precision: Precision, *, mx: MlxRuntime | None = None
) -> Array:
    """Cast normalized visual input to ``bfloat16`` for ``"fast-bf16"`` once at entry."""
    runtime = cast(MlxRuntime, import_mlx()) if mx is None else mx
    if precision == "fast-bf16" and images.dtype != runtime.bfloat16:
        return images.astype(runtime.bfloat16)
    return images


def copy_layer[T](source: T, implementation: type[T]) -> T:
    """Copy a flat MLX module's state onto another subclass without altering parameter paths."""
    result: T = implementation.__new__(implementation)
    source_obj: object = source
    result_obj: object = result
    if isinstance(source_obj, dict) and isinstance(result_obj, dict):
        dict[object, object].update(
            cast(dict[object, object], result_obj), cast(dict[object, object], source_obj)
        )
    vars(result).update(vars(source))
    return result


class _WeightedLayer(Protocol):
    weight: Array

    def __call__(self, x: Array) -> Array: ...


class _ArrayLayer(Protocol):
    def __call__(self, x: Array) -> Array: ...


class _BoundModuleCall(Protocol):
    def __call__(self, instance: object, x: Array) -> Array: ...


@dataclass(frozen=True, slots=True)
class PrecisionLayers:
    """Cached ``mlx.nn`` subclasses implementing precision casts at boundaries."""

    linear: type[object]
    conv2d: type[object]
    conv_transpose2d: type[object]
    layer_norm: type[object]
    group_norm: type[object]
    rms_norm: type[object]
    gelu: type[object]


def _autocast_subclass(name: str, base: type[object]) -> type[object]:
    base_call = cast(_BoundModuleCall, base.__call__)

    def __call__(self: _WeightedLayer, x: Array) -> Array:
        weight_dtype = self.weight.dtype
        if x.dtype != weight_dtype:
            x = x.astype(weight_dtype)
        return base_call(self, x)

    return type(name, (base,), {"__call__": __call__})


def _float32_subclass(
    name: str, base: type[object], *, cast_back: bool, mx: MlxRuntime
) -> type[object]:
    fp32 = mx.float32
    base_call = cast(_BoundModuleCall, base.__call__)

    def __call__(self: _ArrayLayer, x: Array) -> Array:
        in_dtype = x.dtype
        out = base_call(self, x if in_dtype == fp32 else x.astype(fp32))
        return out.astype(in_dtype) if cast_back and out.dtype != in_dtype else out

    return type(name, (base,), {"__call__": __call__})


@lru_cache(maxsize=4)
def precision_layers(
    nn_module: object | None = None, *, mx: MlxRuntime | None = None
) -> PrecisionLayers:
    """Build and cache ``Autocast*`` / ``Float32*`` layer subclasses for ``nn_module``."""
    nn = import_module("mlx.nn") if nn_module is None else nn_module
    runtime = cast(MlxRuntime, import_mlx()) if mx is None else mx

    def cls(attr: str) -> type[object]:
        return cast(type[object], getattr(nn, attr))

    return PrecisionLayers(
        linear=_autocast_subclass("AutocastLinear", cls("Linear")),
        conv2d=_autocast_subclass("AutocastConv2d", cls("Conv2d")),
        conv_transpose2d=_autocast_subclass("AutocastConvTranspose2d", cls("ConvTranspose2d")),
        layer_norm=_float32_subclass(
            "Float32LayerNorm", cls("LayerNorm"), cast_back=False, mx=runtime
        ),
        group_norm=_float32_subclass(
            "Float32GroupNorm", cls("GroupNorm"), cast_back=False, mx=runtime
        ),
        rms_norm=_float32_subclass(
            "Float32RMSNorm", cls("RMSNorm"), cast_back=False, mx=runtime
        ),
        gelu=_float32_subclass("Float32GELU", cls("GELU"), cast_back=True, mx=runtime),
    )


__all__ = [
    "PRECISIONS",
    "Precision",
    "PrecisionLayers",
    "cast_visual_input",
    "check_matmul_precision",
    "copy_layer",
    "parse_precision",
    "precision_layers",
    "reduced_float32_matmul",
    "request_precision",
    "require_runtime",
]

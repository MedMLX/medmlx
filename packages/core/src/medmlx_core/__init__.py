"""Shared MLX runtime for MedMLX model packages."""

import sys as _sys
from importlib.metadata import version as _distribution_version
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from medmlx_core.checkpoints import (
        mapping_from_pairs,
        tensor_mapping_from_payload,
    )
    from medmlx_core.declarations import ModelDeclaration
    from medmlx_core.errors import (
        AssetNotReadyError,
        InvalidInputError,
        MedmlxError,
        MissingDependencyError,
        ModelExecutionError,
    )
    from medmlx_core.group_norm import group_norm_affine_from_partials
    from medmlx_core.hole_fill import fill_small_holes_fp32, small_components
    from medmlx_core.layout import (
        conv3d_weight_to_mlx,
        conv_transpose3d_weight_to_mlx,
        require_ncdhw,
        to_ncdhw,
        to_ndhwc,
        tokens_from_ncdhw,
        tokens_to_ncdhw,
    )
    from medmlx_core.nax_conv import nax_group_norm_conv3d
    from medmlx_core.ops import (
        as_fp32,
        avg_pool3d_ncdhw,
        concat_channels_ncdhw,
        conv3d_ncdhw,
        conv_transpose3d_ncdhw,
        group_norm_ncdhw,
        linear,
        pad_spatial_trailing_ncdhw,
        silu,
        split_conv3d_ncdhw,
        split_conv_transpose3d_ncdhw,
        upsample_nearest_ncdhw,
        upsample_trilinear_ncdhw,
    )
    from medmlx_core.precision import Float32Operators
    from medmlx_core.resize_2d import interpolate_bicubic, interpolate_bilinear
    from medmlx_core.rope_2d import apply_rope, apply_rope_keys, rotary_qk
    from medmlx_core.runtime import (
        CACHE_LIMIT_VARIABLE,
        MLX_EXTRA,
        TF32_VARIABLE,
        MlxHostReport,
        apple_gpu_generation,
        apply_default_cache_limit,
        bounded_cache_limit,
        cache_limit_bytes,
        evaluate,
        import_mlx,
        mlx_default_device_name,
        probe_mlx_runtime,
        recommended_cache_limit_bytes,
        request_tf32,
        require_full_float32,
        require_mlx_device,
        require_mlx_runtime,
        require_tf32,
        supports_nax,
        supports_pre_nax_simdgroup_conv,
    )
    from medmlx_core.sliding_window import (
        compute_importance_map,
        dense_patch_slices,
        sliding_window_inference,
        sliding_window_labels,
    )
    from medmlx_core.upsample import deconv2x_ncdhw
    from medmlx_core.weights import DownloadProgress, weights_dir, weights_revision

from medmlx_core.runtime import default_full_float32

# Set the default before this package runs MLX operations. An earlier MLX
# operation elsewhere in the process may already have fixed its setting.
if _sys.platform == "darwin":
    default_full_float32()

__version__ = _distribution_version("medmlx-core")

_LAZY: dict[str, str] = {
    "CACHE_LIMIT_VARIABLE": "medmlx_core.runtime",
    "MLX_EXTRA": "medmlx_core.runtime",
    "TF32_VARIABLE": "medmlx_core.runtime",
    "AssetNotReadyError": "medmlx_core.errors",
    "DownloadProgress": "medmlx_core.weights",
    "Float32Operators": "medmlx_core.precision",
    "InvalidInputError": "medmlx_core.errors",
    "MedmlxError": "medmlx_core.errors",
    "MissingDependencyError": "medmlx_core.errors",
    "MlxHostReport": "medmlx_core.runtime",
    "ModelDeclaration": "medmlx_core.declarations",
    "ModelExecutionError": "medmlx_core.errors",
    "apple_gpu_generation": "medmlx_core.runtime",
    "apply_default_cache_limit": "medmlx_core.runtime",
    "bounded_cache_limit": "medmlx_core.runtime",
    "cache_limit_bytes": "medmlx_core.runtime",
    "apply_rope": "medmlx_core.rope_2d",
    "apply_rope_keys": "medmlx_core.rope_2d",
    "as_fp32": "medmlx_core.ops",
    "avg_pool3d_ncdhw": "medmlx_core.ops",
    "compute_importance_map": "medmlx_core.sliding_window",
    "concat_channels_ncdhw": "medmlx_core.ops",
    "conv3d_ncdhw": "medmlx_core.ops",
    "conv3d_weight_to_mlx": "medmlx_core.layout",
    "conv_transpose3d_ncdhw": "medmlx_core.ops",
    "conv_transpose3d_weight_to_mlx": "medmlx_core.layout",
    "deconv2x_ncdhw": "medmlx_core.upsample",
    "dense_patch_slices": "medmlx_core.sliding_window",
    "evaluate": "medmlx_core.runtime",
    "fill_small_holes_fp32": "medmlx_core.hole_fill",
    "group_norm_affine_from_partials": "medmlx_core.group_norm",
    "group_norm_ncdhw": "medmlx_core.ops",
    "import_mlx": "medmlx_core.runtime",
    "interpolate_bicubic": "medmlx_core.resize_2d",
    "interpolate_bilinear": "medmlx_core.resize_2d",
    "linear": "medmlx_core.ops",
    "mapping_from_pairs": "medmlx_core.checkpoints",
    "mlx_default_device_name": "medmlx_core.runtime",
    "nax_group_norm_conv3d": "medmlx_core.nax_conv",
    "pad_spatial_trailing_ncdhw": "medmlx_core.ops",
    "probe_mlx_runtime": "medmlx_core.runtime",
    "recommended_cache_limit_bytes": "medmlx_core.runtime",
    "request_tf32": "medmlx_core.runtime",
    "require_full_float32": "medmlx_core.runtime",
    "require_mlx_device": "medmlx_core.runtime",
    "require_mlx_runtime": "medmlx_core.runtime",
    "require_ncdhw": "medmlx_core.layout",
    "require_tf32": "medmlx_core.runtime",
    "rotary_qk": "medmlx_core.rope_2d",
    "silu": "medmlx_core.ops",
    "sliding_window_inference": "medmlx_core.sliding_window",
    "sliding_window_labels": "medmlx_core.sliding_window",
    "small_components": "medmlx_core.hole_fill",
    "split_conv3d_ncdhw": "medmlx_core.ops",
    "split_conv_transpose3d_ncdhw": "medmlx_core.ops",
    "supports_nax": "medmlx_core.runtime",
    "supports_pre_nax_simdgroup_conv": "medmlx_core.runtime",
    "tensor_mapping_from_payload": "medmlx_core.checkpoints",
    "to_ncdhw": "medmlx_core.layout",
    "to_ndhwc": "medmlx_core.layout",
    "tokens_from_ncdhw": "medmlx_core.layout",
    "tokens_to_ncdhw": "medmlx_core.layout",
    "upsample_nearest_ncdhw": "medmlx_core.ops",
    "upsample_trilinear_ncdhw": "medmlx_core.ops",
    "weights_dir": "medmlx_core.weights",
    "weights_revision": "medmlx_core.weights",
}

__all__ = [
    "CACHE_LIMIT_VARIABLE",
    "MLX_EXTRA",
    "TF32_VARIABLE",
    "AssetNotReadyError",
    "DownloadProgress",
    "Float32Operators",
    "InvalidInputError",
    "MedmlxError",
    "MissingDependencyError",
    "MlxHostReport",
    "ModelDeclaration",
    "ModelExecutionError",
    "apple_gpu_generation",
    "apply_default_cache_limit",
    "apply_rope",
    "apply_rope_keys",
    "as_fp32",
    "avg_pool3d_ncdhw",
    "bounded_cache_limit",
    "cache_limit_bytes",
    "compute_importance_map",
    "concat_channels_ncdhw",
    "conv3d_ncdhw",
    "conv3d_weight_to_mlx",
    "conv_transpose3d_ncdhw",
    "conv_transpose3d_weight_to_mlx",
    "deconv2x_ncdhw",
    "default_full_float32",
    "dense_patch_slices",
    "evaluate",
    "fill_small_holes_fp32",
    "group_norm_affine_from_partials",
    "group_norm_ncdhw",
    "import_mlx",
    "interpolate_bicubic",
    "interpolate_bilinear",
    "linear",
    "mapping_from_pairs",
    "mlx_default_device_name",
    "nax_group_norm_conv3d",
    "pad_spatial_trailing_ncdhw",
    "probe_mlx_runtime",
    "recommended_cache_limit_bytes",
    "request_tf32",
    "require_full_float32",
    "require_mlx_device",
    "require_mlx_runtime",
    "require_ncdhw",
    "require_tf32",
    "rotary_qk",
    "silu",
    "sliding_window_inference",
    "sliding_window_labels",
    "small_components",
    "split_conv3d_ncdhw",
    "split_conv_transpose3d_ncdhw",
    "supports_nax",
    "supports_pre_nax_simdgroup_conv",
    "tensor_mapping_from_payload",
    "to_ncdhw",
    "to_ndhwc",
    "tokens_from_ncdhw",
    "tokens_to_ncdhw",
    "upsample_nearest_ncdhw",
    "upsample_trilinear_ncdhw",
    "weights_dir",
    "weights_revision",
]


def __getattr__(name: str) -> object:
    """Import a root export on first access so ``import medmlx_core`` stays light."""
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    value = getattr(import_module(module), name)
    globals()[name] = value
    return value

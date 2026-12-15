"""Shared MLX runtime for MedMLX model packages."""

from importlib.metadata import version as _distribution_version
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from medmlx_core.sliding_window import (
        compute_importance_map,
        dense_patch_slices,
        sliding_window_inference,
        sliding_window_labels,
    )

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
    MLX_EXTRA,
    TF32_VARIABLE,
    MlxHostReport,
    apple_gpu_generation,
    default_full_float32,
    evaluate,
    import_mlx,
    mlx_default_device_name,
    probe_mlx_runtime,
    request_tf32,
    require_full_float32,
    require_mlx_device,
    require_mlx_runtime,
    require_tf32,
    supports_nax,
    supports_pre_nax_simdgroup_conv,
)
from medmlx_core.upsample import deconv2x_ncdhw
from medmlx_core.weights import DownloadProgress, weights_dir, weights_revision

# Set the default before this package runs MLX operations. An earlier MLX
# operation elsewhere in the process may already have fixed its setting.
default_full_float32()

__version__ = _distribution_version("medmlx-core")

__all__ = [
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
    "apply_rope",
    "apply_rope_keys",
    "as_fp32",
    "avg_pool3d_ncdhw",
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

# The sliding window imports MLX at module level, so load it on first use to
# keep `import medmlx_core` from importing MLX.
_LAZY = {
    "compute_importance_map": "medmlx_core.sliding_window",
    "dense_patch_slices": "medmlx_core.sliding_window",
    "sliding_window_inference": "medmlx_core.sliding_window",
    "sliding_window_labels": "medmlx_core.sliding_window",
}


def __getattr__(name: str) -> object:
    """Import a sliding-window name on first access and cache it in the module."""
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    value = getattr(import_module(module), name)
    globals()[name] = value
    return value

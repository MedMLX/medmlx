# medmlx-core release notes

## 0.3.6

Adds shared Metal 3D normalization and dual-input convolution kernels, cuts memory on large 3D convolutions, and speeds up sliding-window stitching.

### Highlights

- **Shared Metal 3D normalization and fused convolutions.** Adds native NDHWC instance and group normalization kernels (`instance_norm_affine_ndhwc`, `dual_instance_norm_add_act_ndhwc`, `group_norm_affine_ndhwc`), adds fused activation and residual options to `native_group_norm`, and adds `nax_dual_conv3d` to sum two 3×3×3 convolutions in one M5 kernel without concatenating inputs.
- **Lower peak memory on large 3D convolutions.** Depth-slabbed 3D convolutions wait for the GPU between slabs so large volumes no longer hold a second output copy when the CPU is busy (on a loaded M5 Max, 6 of 130 convolutions on a 256×512×512 FP16 volume previously peaked near 10 GB instead of 5.3 GB; [measurements](https://github.com/MedMLX/medmlx/blob/core-v0.3.6/packages/core/docs/technical.md#3d-convolution-depth-slabs)). Full-precision 3D convolutions also check borders inline instead of allocating a padded input copy.
- **Faster sliding-window accumulation and Metal streaming.** Sliding-window inference accumulates slabs in a ring buffer (`14.0 ms` vs `15.0 ms` per warm call on an M5 Max 16-channel CT crop), exports `MlxSlabAccumulator` from `medmlx_core.sliding_window`, and accepts an `mlx_sink` callback to reduce output slabs directly on Metal.
- **Slab eligibility and runtime compatibility.** Exposes convolution slab eligibility checks before block compilation, applies model-specific NAX settings to flash attention, accepts local and post-release MLX builds (`0.32.5+metal`, `0.32.5.post1`), and adds the `medmlx-core[postprocess]` extra with support for nonstandard boolean arrays in largest-component filtering.

## 0.3.5

Sliding-window inference can now overlap Metal prediction with stitching, and models can resample 3D volumes and restore segmentation labels on Metal.

### Highlights

- **Overlap prediction with stitching.** Set `overlap_prediction=True` when the predictor returns arrays that stay unchanged between calls. On an M5 Max, a synthetic 3D convolution benchmark with four windows per batch took 69 ms per warm call, down from 85 ms. [Benchmark details](https://github.com/MedMLX/medmlx/blob/core-v0.3.5/packages/core/docs/technical.md#optional-predictionstitching-overlap)
- **Read single-channel 4D NIfTI images.** Pass `allow_singleton_channel=True` to read a volume with one trailing channel on its original 3D grid. Compressed NIfTI output uses parallel gzip and supports writes from forked workers.
- **Run more operations on Metal.** Model runtimes can use shared 3D convolution kernels, flash attention for 32-wide heads and nearest-neighbor resampling for label maps.

### Fixes

- **Preserve output planes in strided convolutions.** Splitting a convolution with a stride above two could duplicate or drop planes on rectangular volumes. The split and full operations now select the same output grid.

# medmlx-core release notes

## 0.3.6

Adds shared Metal 3D normalization and fused convolutions, speeds up sliding-window stitching, and tightens NIfTI and weight-cache safety checks.

### Highlights

- **More 3D operations on Metal.** Model runtimes can use shared Metal instance and group normalization, fused residual activations, and dual-input 3D convolutions without extra input copies.
- **Faster sliding-window stitching.** Warm sliding-window calls drop from 15.0 ms to 14.0 ms on an M5 Max CT crop, and runtimes can stream stitched slabs directly on Metal with `MlxSlabAccumulator`.
- **Safer image loading and weight caches.** `read_volume` and graph execution reject oversized NIfTI headers and tensors before allocating memory, and managed weight caches verify directory ownership and permissions.
- **Optional postprocessing and selective weights.** Install `medmlx-core[postprocess]` for SciPy-backed largest-component filtering, and automatic downloads now support selective `siam-v4` model weights.

### Fixes

- **Prevent memory spikes in large 3D convolutions.** Under heavy CPU load, large 3D convolutions on M5 Macs could temporarily double peak memory (near 10 GB instead of 5.3 GB on a 256×512×512 FP16 volume). [Measurements](https://github.com/MedMLX/medmlx/blob/core-v0.3.6/packages/core/docs/technical.md#3d-convolution-depth-slabs)
- **Accept local and post-release MLX versions.** Runtime checks now accept version strings such as `0.32.5+metal` and `0.32.5.post1`.
- **Handle nonstandard boolean masks.** Largest-component filtering now handles arbitrary boolean byte values and raises a clear missing-dependency error when SciPy is not installed.

## 0.3.5

Sliding-window inference can now overlap Metal prediction with stitching, and models can resample 3D volumes and restore segmentation labels on Metal.

### Highlights

- **Overlap prediction with stitching.** Set `overlap_prediction=True` when the predictor returns arrays that stay unchanged between calls. On an M5 Max, a synthetic 3D convolution benchmark with four windows per batch took 69 ms per warm call, down from 85 ms. [Benchmark details](https://github.com/MedMLX/medmlx/blob/core-v0.3.5/packages/core/docs/technical.md#optional-predictionstitching-overlap)
- **Read single-channel 4D NIfTI images.** Pass `allow_singleton_channel=True` to read a volume with one trailing channel on its original 3D grid. Compressed NIfTI output uses parallel gzip and supports writes from forked workers.
- **Run more operations on Metal.** Model runtimes can use shared 3D convolution kernels, flash attention for 32-wide heads and nearest-neighbor resampling for label maps.

### Fixes

- **Preserve output planes in strided convolutions.** Splitting a convolution with a stride above two could duplicate or drop planes on rectangular volumes. The split and full operations now select the same output grid.

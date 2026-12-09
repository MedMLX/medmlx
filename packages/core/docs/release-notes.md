# medmlx-core release notes

## 0.3.6 (local candidate)

LesionDiffusion and the CT/MR generator can check whether a 3D convolution fits in one slab before compiling a model block. Their model-specific NAX settings also apply to flash attention.

- Runtime readiness accepts supported local and post-release MLX builds, including `0.32.5+metal` and `0.32.5.post1`.
- Install `medmlx-core[postprocess]` to use SciPy for largest-component filtering. The filter now handles nonstandard in-memory boolean representations.
- `nax_dual_conv3d` sums two 3×3×3 convolutions of same-shaped FP32 inputs in one kernel on M5 Macs, so a U-Net decoder can convolve an upsampled tensor and its skip without building the concatenated input.
- Sliding-window inference on Metal took 14.0 ms per warm call instead of 15.0 ms on an M5 Max, for a CT crop with a 16-channel test predictor. `MlxSlabAccumulator` is now exported from `medmlx_core.sliding_window` for runtimes that stitch their own window predictions.
- Large 3D convolutions on M5 Macs no longer hold a second copy of their output when the CPU is busy. On a loaded M5 Max, 6 of 130 convolutions of a 256×512×512 FP16 volume had peaked near 10 GB instead of 5.3 GB. [Measurements](https://github.com/MedMLX/medmlx/blob/core-v0.3.6/packages/core/docs/technical.md#3d-convolution-depth-slabs)

## 0.3.5

Sliding-window inference can now overlap Metal prediction with stitching, and models can resample 3D volumes and restore segmentation labels on Metal.

### Highlights

- **Overlap prediction with stitching.** Set `overlap_prediction=True` when the predictor returns arrays that stay unchanged between calls. On an M5 Max, a synthetic 3D convolution benchmark with four windows per batch took 69 ms per warm call, down from 85 ms. [Benchmark details](https://github.com/MedMLX/medmlx/blob/core-v0.3.5/packages/core/docs/technical.md#optional-predictionstitching-overlap)
- **Read single-channel 4D NIfTI images.** Pass `allow_singleton_channel=True` to read a volume with one trailing channel on its original 3D grid. Compressed NIfTI output uses parallel gzip and supports writes from forked workers.
- **Run more operations on Metal.** Model runtimes can use shared 3D convolution kernels, flash attention for 32-wide heads and nearest-neighbor resampling for label maps.

### Fixes

- **Preserve output planes in strided convolutions.** Splitting a convolution with a stride above two could duplicate or drop planes on rectangular volumes. The split and full operations now select the same output grid.

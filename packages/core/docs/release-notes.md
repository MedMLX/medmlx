# medmlx-core release notes

## 0.3.10 (unreleased)

Volume size limits now come from the Mac's memory instead of fixed ceilings, so large CT scans that the runtimes can stream are no longer rejected before inference.

### Highlights
- **Memory-based size limits.** `read_volume` used to reject volumes over 256 million voxels, 1 GiB decoded or 1 GiB compressed. A decoded volume may now use half of physical memory (64 GiB on a 128 GiB Mac). Set `MEDMLX_MAX_VOLUME_BYTES` to a byte count such as `96G`, or to `unlimited`. The new `medmlx_core.budget` module applies the same limit for other packages.
- **Header-only admission.** `inspect_volume` runs every check `read_volume` can decide from the header (container, 3D shape, voxel type, size, compression ratio, units, affine and voxel sizes) without decoding the voxels. Preflight uses it to accept exactly the inputs the runtimes will read.

- **Faster volume I/O and resampling.** NIfTI compression, layout copies and NumPy resampling used at most 8 threads. They now use every CPU, which wrote a float32 CT 1.75x faster and resampled it 1.24x faster on an 18-core M5 Max, with byte-identical output.
- **One cache limit for every runtime.** `medmlx_core.runtime.bounded_cache_limit` caps MLX's cache of freed buffers for a run, keeps a stricter caller limit and restores it afterwards. `cache_limit_bytes` reads `MEDMLX_MLX_CACHE_LIMIT_MB` on its own.

### Fixes
- **Sheared grids.** `write_volume` used to code a qform that could not represent shear alongside the sheared sform, so strict readers saw two grids and rejected the file. A sheared affine now keeps only its sform, and `qform_code` is 0. The new `set_spatial_forms` helper applies the same rule for other writers.
- **Offline refreshes.** Refreshing weights without a Hub connection could record old files as the newly pinned revision. `weights_dir` and `download_weights` now contact the Hub first and raise `AssetNotReadyError` when it cannot be reached.

### Upgrade notes
- **Old weight caches.** Weights left in the older top-level cache folder are no longer copied into the current layout, so those models download once more. The old files stay where they are and can be deleted.
- **Malformed-file checks are unchanged.** The 32767 voxels per axis limit, the 16 MiB header limit and the 2048:1 gzip ratio limit still apply.
- **Error text.** Size rejections now read `<role> decoded volume requires N bytes (...); the memory budget is ...`, so callers matching the old `voxels; limit is` text need updating.
- **Chunked slabs return labels only.** `MlxSlabAccumulator` now requires `label_ids` with `channel_chunk_size`, and its `workspace` argument is gone. No MedMLX runtime used either option for scores.

## 0.3.9

MedMLX runtimes can now save and replace outputs on exFAT and FAT drives that don’t support hard links.

### Highlights
- **Larger CT volumes.** Core used to count eight bytes per voxel when reading a scaled 16-bit NIfTI scan as float32. It now counts four, so more scans fit under the array size limit. Peak memory use can still exceed that limit.
- **DICOM segmentation outputs.** Model packages can now identify DICOM SEG files as `dicom_seg` in their output metadata.

### Fixes
- **Split 3D convolutions.** Splitting a volume into chunks smaller than the overlap could drop slices. Core now keeps the correct output boundaries for both forward and transposed convolutions.
- **NIfTI data integrity.** Core rejects truncated voxel data and invalid voxel offsets. Writing an integer mask now fails if a value is fractional or outside the output type’s range.
- **Model cache.** A pinned model folder containing only metadata no longer counts as a cached model.

### Upgrade notes
- **Check output permissions.** On Unix, `write_atomic` previously created owner-only files (`0600`). With `umask 022`, new files now default to `0644`, readable by others with folder access. Set `umask 077` before launching Python for owner-only access.
- **Wait for writes to finish.** On drives without hard links, other processes may see a partial file during a copy. An output may briefly disappear during replacement. Wait for the writer to finish before reading the outputs.

## 0.3.8

Pins the weights for the new nnU-Net, TotalSegmentator, Merlin, SIAM, BiomedCLIP, uniGradICON and nnInteractive models, and caps MLX's buffer cache by default.

### Highlights
- **Weights for the new models.** Pins the 76 DKFZ nnU-Net Model Hub checkpoints, the TotalSegmentator v2 MRI model and 25 subtasks, the four Merlin models, SIAM, BiomedCLIP, uniGradICON, multiGradICON and nnInteractive, so `nnunet-mlx` 0.12.0, `totalsegmentator-mlx` 0.5.0, `merlin-mlx` 0.2.0 and the new runtimes download them on first use.
- **Lower memory between cases.** MedMLX caps MLX's cache of freed GPU buffers to fit the Mac's memory. Set `MEDMLX_MLX_CACHE_LIMIT_MB` to a size in MiB, or to `off`, to change it.
- **Leaner NIfTI reading and writing.** Each file is opened once, and large volumes are written without a full-size temporary copy.

### Upgrade notes
- **Removed modules.** `medmlx_core.graph`, `medmlx_core.registration` and `volume_workspace.restored_argmax` are removed; no published MedMLX runtime uses them.

## 0.3.7

Adds shared Metal primitives for 2D and 3D vision models, speeds up NIfTI streaming and sliding-window inference, registers three nnU-Net weight bundles, and removes the PyTorch conversion extra.

### Highlights

- **Shared 2D and 3D Metal operations.** Added reusable Metal kernels for 2D rotary embeddings, bilinear and bicubic resizing, small-component hole filling, 3x3x3 Winograd convolutions, and fused 3D group normalization with convolution.
- **Faster volume loading, resampling, and label stitching.** `read_volume` streams compressed NIfTI files in slabs while verifying gzip trailers, `sliding_window_labels` reduces class labels directly on Metal, and Metal resampling adds a consensus fast path.
- **More automatic nnU-Net weight downloads.** Added pinned automatic downloads for HepaticVessel (`nnunet-hepaticvessel`), VEELA (`nnunet-veela`), and ATLAS 2023 liver (`nnunet-atlas2023-liver`).
- **Explicit Apple GPU capability helpers.** `medmlx_core.runtime` adds typed GPU runtime imports and Apple silicon generation checks so model packages can pick Metal paths without custom hardware probing.

### Fixes

- **Stricter kernel and graph input validation.** Core Metal kernels and saved-graph loading now reject invalid ranks, mismatched dtypes, non-finite numbers, and unsafe output paths before GPU execution.
- **Accurate batch sums and anisotropic 3D convolutions.** Ordered 3D reductions now index partial sums by sample and channel tile and read actual depth and height on anisotropic grids.
- **On-device circular sliding-window padding.** Circular padding in `sliding_window_inference` now concatenates directly on Metal instead of copying tensors through NumPy.

### Upgrade notes

- **Removed `medmlx_core.conversion` and the `conversion` extra.** PyTorch checkpoint conversion now lives in the `conversion/` package of the `medmlx` repository; `medmlx-core` no longer installs PyTorch.
- **Requires `mlx>=0.32.4,<0.33` on macOS arm64.**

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

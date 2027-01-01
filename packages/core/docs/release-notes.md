# medmlx-core release notes

## 0.3.15

Managed downloads now verify cached weight files against the recorded revision before reuse. A partial or mixed checkpoint can no longer pass as a complete download.

### Fixes

- **Repair interrupted downloads.** A retry replaces a weight file that a crash cut short.
- **Use weights on read-only storage.** A complete download no longer needs write access to its folder.
- **Match NiBabel on oblique scans.** Steeply tilted scans now get the same voxel axis order as in NiBabel.

## 0.3.14

Stops wrong results on Macs with an A18 Pro chip, adds MLX 0.33 support and gives runtimes shared code for work they each did on their own.

### Highlights
- **Works with MLX 0.33.** Any release from 0.32.4 through 0.33 is accepted.
- **Weights for nnInteractive v2.0.** Later `nninteractive-mlx` versions download them as `nninteractive-v2`. Version 0.2.0 and earlier keep using v1.0.
- **Detect 16-bit images before they are damaged.** `exceeds_8_bits` in `medmlx_core.images` finds color TIFF and PNG files that Pillow opens as 8-bit RGB, which turns a 12-bit image almost black.
- **Normalize a volume in slabs.** `group_norm_moments` and `group_norm_affine_from_moments` give the same bits as normalizing the whole volume at once.
- **Less code in each runtime.** `try_nax_conv3d` picks the M5 convolution when it is supported and faster, `LoadedModel` handles opening and closing a model, and `parse_precision` accepts a runtime's own precision names.

### Fixes
- **M5-only convolutions stay off on A18 Pro Macs.** This chip reports the same GPU generation as an M5 but has no neural accelerators, so those convolutions could return wrong values. It now uses the standard path, as MLX does.

## 0.3.13

Lets a model download only the weights a run needs.

### Highlights
- **Smaller first downloads.** `weights_dir`, `model_folder` and `cached_weights` accept `folders`, so a model with several weight folders can fetch the ones it uses and add the rest later. Later `totalsegmentator-mlx` versions use it to download 66 MB for fast mode instead of 824 MB.

### Upgrade notes
- **BiomedCLIP weights no longer download.** The model has been retired.

## 0.3.12

Fixes small normalization errors in padded scans and adds smaller weights for MLX-Reason-CT.

### Highlights
- **BF16 weights for MLX-Reason-CT.** `mlx-reason-ct-bf16` is an 8.7 GB download for later `mlx-reason-ct` versions. Version 0.10.1 and earlier keep using the FP32 weights.

### Fixes
- **Padded scans are normalized precisely.** When the first voxel was far from the rest of the scan, group and instance normalization scales were off by up to 0.6% on real CT. In tests on three contrast CTs, SwinUNETR and UNesT masks changed by 0 to 2 voxels.
- **Clearer `weights_path` error.** The message no longer suggests a `medmlx setup` command that could name the wrong model.

## 0.3.11

Reports download and stage progress, and stops wrong results from M5-only kernels on older Macs.

### Highlights
- **Follow a run's progress.** Programs can receive download bytes and stage changes while a model runs. See `medmlx_core.progress`.
- **Interactive SAM 3 weights download automatically.** The `sam3-interactive` weights are fetched on first use.

### Fixes
- **M5-only convolutions stop on older GPUs.** Calling them directly on an M4 or earlier returned wrong values. They now raise `RuntimeError`.
- **Label resampling rejects wide label types.** `nearest_labels` used to wrap values above 255. It now requires uint8 labels.
- **Commands reject NaN and infinity.** Model commands report them as an error in options and results instead of a traceback.
- **MLX's Winograd switch is respected.** `uses_winograd` now returns false when `MLX_CONV_WINOGRAD=0`.

## 0.3.10

Runs larger scans by basing size limits on the Mac's memory, and works with Hugging Face Hub 2.

### Highlights
- **Larger scans are accepted.** `read_volume` used to reject volumes over 256 million voxels or 1 GiB. A decoded volume can now use half of physical memory. Set `MEDMLX_MAX_VOLUME_BYTES` to a size such as `96G`, or to `unlimited`.
- **Check a scan without loading it.** `inspect_volume` checks the shape, size, units and geometry from the file header.
- **Faster volume I/O.** NIfTI compression and resampling now use every CPU core. On an 18-core M5 Max, writing a float32 CT is 1.75x faster and resampling is 1.24x faster.
- **One cache setting for every model.** `bounded_cache_limit` in `medmlx_core.runtime` limits MLX's memory cache during a run and restores your setting afterwards.
- **Hugging Face Hub 2 support.** Works with Hub 1.33 through 2.x.

### Fixes
- **Sheared scans can be opened again.** Files with a sheared orientation were written with two conflicting grids, which strict readers rejected.
- **Offline refreshes keep the right version.** Refreshing weights without a connection could record old files as the new version. It now raises `AssetNotReadyError`.

### Upgrade notes
- **Some models download again.** Weights in the older top-level cache folder are no longer reused. You can delete the old files.
- **Size errors read differently.** Update code that matches the old `voxels; limit is` text.
- **`MlxSlabAccumulator` changes.** `channel_chunk_size` now requires `label_ids`, and the `workspace` argument is gone.
- Requires [Hugging Face Hub 1.33](https://github.com/huggingface/huggingface_hub/releases/tag/v1.33.0) or later.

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

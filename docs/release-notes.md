# Release notes

## Unreleased

Updates the segmentation extras to MuscleMap 0.4.

### Highlights
- **MuscleMap runs about eight times faster.** The `segment` and `all` extras now install [`musclemap-mlx` 0.4](https://github.com/MedMLX/musclemap-mlx/releases/tag/v0.4.0). A 512×512×99 abdominal CT takes 10 s instead of 80 s on an M5 Max.

### Upgrade notes
- **`musclemap` now defaults to float16 inference.** Its masks differ from the upstream reference in under 0.1% of labeled voxels on the two example scans, and peak MLX memory on the abdominal CT rises from 0.6 to 2.2 GB. Pass `precision=source-fp32` for the float32 masks.

## 0.13.0

Updates segmentation extras with native MLX nnU-Net training, adds training entry points to model discovery, and updates the job preview API.

### Highlights
- **Updated segmentation extras with native MLX nnU-Net training.** The `segment` and `all` extras now install [`nnunet-mlx` 0.11](https://github.com/MedMLX/nnunet-mlx/releases/tag/v0.11.0) and [`totalsegmentator-mlx` 0.4.2](https://github.com/MedMLX/totalsegmentator-mlx/releases/tag/v0.4.2). `nnunet-mlx` 0.11 adds native nnU-Net training with warm-start and resume, plus direct inference for v1 SafeTensors model folders.
- **Training entry points and `correspondence` task in model declarations.** Runtimes can declare an optional `train` entry point and the `correspondence` task. Model discovery, `describe_model()`, and `list_models()` expose `train` when declared.

### Upgrade notes
- **Replaced `preview_job_output` with `preview_job_output_with_summary`.** Update callers of the removed helper to use the new summary-enabled function.
- Requires [`medmlx-core` 0.3.3](https://github.com/MedMLX/medmlx/releases/tag/core-v0.3.3) and `filelock>=4.3.0` (4.3.3).

## 0.12.0

The `vision` and `all` extras now use [MLX-Radiomics 1.3](https://github.com/MedMLX/mlx-radiomics/releases/tag/v1.3.0). MLX-Radiomics 1.3.0 adds ten 3D ROI moment invariants and connected-lesion extraction to its Python API, and changes some numerical results for existing features and filters.

## 0.11.0

Simplifies the Python and CLI run interfaces, speeds up follow-up decisions in `reason-ct-tools`, adds result-level summaries and previews, and standardizes mask and precision arguments across runtimes.

### Highlights
- **Faster follow-up decisions in `reason-ct-tools`.** Decisions after the first take about 2 s instead of 12 s on an M5 Max (LUNA16 chest CT with two segmented candidates) by reusing the CT decoder state via `prefill_reuse="fast"`.
- **Result-level summaries and previews.** `RunResult` and cohort `CaseResult` now provide `result.summarize("mask")` and `result.preview("mask")`. Both label regions from the run's artifacts and resolve relative paths against `root`.
- **Automatic unit conversion for meter and micron NIfTI headers.** `segresnet-renal-cect`, `totalsegmentator`, `musclemap`, and `fdg-pet-ct` now convert meter and micron headers to millimeters instead of rejecting them.
- **Simpler, typed runtime declarations.** Model declarations can omit `run` (defaulting to the module's `run` function; workflows still declare it). Annotating `MODEL: ModelDeclaration` lets type checkers catch misspelled or mistyped fields before runtime.

### Fixes
- **`medmlx run` works with type-only annotations.** Runtimes such as `biomedparse-v2` failed with `NameError: name 'PathLike' is not defined` because the CLI evaluated every parameter annotation; it now evaluates only annotations for arguments passed on the command line.
- **`mlx-generate-ctmr-ct` downloads files needed for learned paired CT.** The updated weights revision adds the anatomy config files so `anatomy` runs no longer fail asking for `mask_label_dict_path`; existing caches keep their weights and fetch only those two files.
- **`flexray` downloads all five ensemble members.** The updated weights revision adds the four remaining members alongside the `flux0375` flagship (2.0 GB total) so `ensemble=True` needs no separate snapshot; existing caches fetch only the new members.
- **`reason-ct-tools` readiness and download progress.** Readiness now inspects each model in `weights_from` (fixing `run_ready=false` on cached weights) and stops listing explicit weight folders as unchecked inputs; setup progress now reports download bytes for workflow models.
- **`reason-ct-tools` completes longer interpretations.** Raised its default `max_new_tokens` from 512 to 1024 so longer reports (such as an 813-token LUNA16 chest CT interpretation) no longer stop incomplete.
- **Tilde expansion in `root` paths.** Python calls accepting `root` (run, cohort, summary, preview, and DICOM helpers) now expand `~` consistently instead of rejecting `"~/..."` or looking for a literal `~` folder.
- **Consistent error type for non-NIfTI outputs.** `summarize_output` and `preview_output` now raise `ValueError` instead of nibabel's `ImageFileError` on non-NIfTI files. This covers PNG and `.npy` masks from runtimes such as `flexray` and `sam3`.
- **Fixed MCP smoke walkthrough.** Updated the walkthrough to pass `label_map_path` instead of `labels_path` and read the PET output from `outputs["image"]`.

### Upgrade notes
- **Pass runner arguments as keywords to `medmlx.run` and `start`.** The `arguments=` dict is removed, and `root` is reserved so no runner may name a parameter `root`:

```diff
-medmlx.run("mlx-segment-ct", arguments={"image_path": "ct.nii.gz", "output_dir": "seg"})
+medmlx.run("mlx-segment-ct", image_path="ct.nii.gz", output_dir="seg")
```

- **Drop `--arg` in `medmlx run`.** Pass `KEY=VALUE` pairs directly after the model ID; `KEY:=JSON` and `--arguments FILE` work as before:

```diff
-medmlx run mlx-segment-ct --arg image_path=ct.nii.gz output_dir=seg
+medmlx run mlx-segment-ct image_path=ct.nii.gz output_dir=seg
```

- **Single-run validation moved to `check`.** Readiness commands now verify only model installation and Metal availability, dropping `ready` (use `runtime_ready`), `inputs_validated`, and `weights_validated`. Validate one run's arguments, paths, weights, and NIfTI headers via `medmlx check`, `medmlx.check_run()`, or the `check_run` MCP tool:

```diff
-medmlx readiness mlx-segment-ct --arg image_path=ct.nii.gz output_dir=seg
+medmlx check mlx-segment-ct image_path=ct.nii.gz output_dir=seg
```

- **Standardized mask argument names and `precision` values.** Masks are named for their role, `precision` values use `<arithmetic>-<dtype>`, and `totalsegmentator` reports `source-fp32` in `details["precision"]`:

| Model | Before | Now |
| :--- | :--- | :--- |
| `fdg-pet-ct`, `mlx-generate-ctmr-ct` | `mask_path` | `label_map_path` |
| `medsam2` | `mask_path`, also as a `prompts` key | `prompt_mask_path` |
| `segresnet-renal-cect` | `precision="torch-order-fp32"` | `precision="source-fp32"` |
| `nnunet-*`, `mrsegmentator`, `siam` | `precision="native"`, `"torch-order-fp32"` | `precision="fast-fp32"`, `"source-fp32"` |
| `mlx-reason-ct` | `precision="bfloat16_fast"`, `"bfloat16"` | `precision="fast-bf16"`, `"source-bf16"` |
| `mlx-generate-ctmr-ct`, `-mr`, `-mr-brain` | `precision="fast"`, `"source"` | `precision="fast-fp32"`, `"source-fp32"` |

- **Renamed MCP tool `prepare_model` to `setup_model`.** Its argument and job result are unchanged:

```diff
-prepare_model {"model_id": "lung-nodule"}
+setup_model {"model_id": "lung-nodule"}
```

- **`medmlx checkpoints` takes the model ID positionally:**

```diff
-medmlx checkpoints --model-id nnunet-autopet
+medmlx checkpoints nnunet-autopet
```

- **`medmlx setup` writes errors to stderr.** Failed runs now leave stdout empty and print `medmlx: <message>` to stderr with exit status 1; `medmlx setup --all` keeps per-model `errors` in its JSON result.
- **Removed `job_id` and `jobs` from `summarize_output` and `preview_output`.** Call `result.summarize(role)` and `result.preview(role)` on the returned result instead; MCP tools keep `job_id`:

```diff
-medmlx.summarize_output("segment-ct/mask.nii.gz", job_id=job_id, jobs=jobs)
+result.summarize("mask")
```

- **`mlx-reason-ct` 0.9 defaults and API change.** Answers now default to 1,024 tokens instead of 512, and `mlx_reason_ct.load_model` takes `prefill_reuse` instead of `reuse_prefix`.
- Requires `medmlx-core` 0.3.2 and [`mlx-reason-ct` 0.9](https://github.com/MedMLX/mlx-reason-ct/releases/tag/v0.9.0); extras install [`nnunet-mlx` 0.10](https://github.com/MedMLX/nnunet-mlx/releases/tag/v0.10.0), [`totalsegmentator-mlx` 0.4](https://github.com/MedMLX/totalsegmentator-mlx/releases/tag/v0.4.0), [`segresnet-mlx` 0.6](https://github.com/MedMLX/segresnet-mlx/releases/tag/v0.6.0), [`mlx-generate-ctmr` 0.8](https://github.com/MedMLX/mlx-generate-ctmr/releases/tag/v0.8.0), `mlxradiomics` 1.2, and matching minor releases of every other runtime.

## 0.10.0

Unifies every runtime around a top-level `run` entry point, standardized argument and output names, `load_model` reuse, and a shared `RunResult` return type.

### Upgrade notes
- **Every runtime exports a single top-level `run` function.** Runtimes using other names are no longer discovered, and `run_ct`, `renal_cect`, and per-backbone RadImageNet functions are removed. Each runtime exposes the same arguments listed by `medmlx describe`:

```diff
-from totalsegmentator_mlx.medmlx import run
+from totalsegmentator_mlx import run
-from radimagenet_mlx.medmlx import resnet50
+from radimagenet_mlx import run   # run(model="radimagenet-resnet50", ...)
-from nnunet_mlx.named_models import liver
+from nnunet_mlx.named_models.liver import run
```

- **Standardized input arguments and named channel maps.** Multi-image models now accept `image_paths` as a channel-to-path mapping so channel order cannot be swapped by mistake:

| Model | Before | Now |
| --- | --- | --- |
| `nnunet-autopet` | `image_paths=[ct, pet]` | `image_paths={"ct": ..., "pet": ...}` |
| `nnunet-brats2021` | `t1_path`, `t1ce_path`, `t2_path`, `flair_path` | `image_paths={"t1": ..., "t1ce": ..., "t2": ..., "flair": ...}` |
| `segresnet-renal-cect` | `arterial_path`, `venous_path`, `excretory_path` | `image_paths={"arterial": ..., "venous": ..., "excretory": ...}` |
| `sam3` | `text_prompt` | `prompt` |
| `fdg-pet-ct` | `labels_path` | `mask_path` |
| `totalsegmentator` | `prompt` | `classes` |
| `mlx-segment-ct`, `mlx-segment-ctmr` | `prompt`, `label_prompt`, `checkpoint` | `classes`; the model ID selects the checkpoint |
| `segresnet-renal-cect`, `synthseg` | `arithmetic_profile` | `precision` |
| `mlx-generate-ctmr-*`, `nnunet_mlx.run`, `nnunet_mlx.load_model` | `arithmetic` | `precision` |
| `mlxradiomics` | `temporary_dir`, `max_temporary_mib` | `scratch_dir`, `max_scratch_mib` |
| `radimagenet-*` | `backbone` | removed; the model ID selects the backbone |
| `biomedparse-v2` | `tokenizer_path` | removed; the tokenizer is read from `weights_path` |

- **`weights_path` must be a folder.** Passing a weights file directly is refused. For MedSAM2, pick another file inside that folder with `checkpoint="MedSAM2_latest.safetensors"`.
- **Standardized output role names.** Output roles now describe their content:

| Model | Before | Now |
| --- | --- | --- |
| `lesiondiffusion` | `synthetic_image`, `raw_synthetic_image`, `target_mask` | `image`, `raw_image`, `mask` |
| `medsam2` | `overlay` | `preview` |
| `mlx-generate-ctmr-*` | `synthetic_image` | `image` |
| `fdg-pet-ct` | `pet` | `image` |
| `sam3` | `masks`, `prediction` | `mask`, `detections` |
| `flexray` | `display_source`, `prediction` | `preview`, `metadata` |
| `radimagenet-*` | `features_npy`, `spatial_features_npy`, `predictions_npy`, `features_json` | `features`, `spatial_features`, `predictions`, `metadata` |
| `mlxradiomics` | `features_json`, `features_csv` | `features`, `features_table` |
| `mlx-reason-ct` | `run` | `metadata` |
| `biomedparse-v2` | `receipt` | `metadata` |

- **Single-mask runtimes write directly to `output_dir`.** Other output file names are unchanged:

| Model | Before | Now |
| --- | --- | --- |
| `swin-unetr` | `<image>/<image>_trans.nii.gz` | `mask.nii.gz` |
| `flexible-unet` | `<image>/<image>_trans.png` | `mask.png` |
| `segresnet-renal-cect` | `<bundle>_mask.nii.gz` | `mask.nii.gz` |
| `medsam2` | `medsam2_mask.nii.gz`, `medsam2_overlay.png` | `mask.nii.gz`, `preview.png` |
| `mlx-segment-ct`, `mlx-segment-ctmr` | `mlx_segment_ct_mask.nii.gz` | `mask.nii.gz` |

- **Model reuse standardized on `load_model`.** Cohort reuse for `nnunet-liver`, `totalsegmentator`, `flexible-unet`, and RadImageNet now uses `load_model`, removing `prepare`, `PreparedModel`, `FeatureSession`, and `prepare_liver`. `mlx_reason_ct.load_model(image_path=...)` keeps one CT encoded for follow-up questions passed via `history`, and LesionDiffusion uses `lesiondiffusion_mlx.load_model()` in place of `generate(prepared=PreparedGeneration())`.
- **`medmlx.run()` and `ModelRun.wait()` return `RunResult`.** Read checked outputs from `result.outputs` alongside the run's artifacts, details, raw result, and job. Cohort cases return as `CaseResult` entries in `RunResult.cases`:

```diff
 result = medmlx.run("nnunet-liver", arguments={"image_path": "ct.nii.gz", "output_dir": "out"})
-mask = result["result"]["outputs"]["mask"]
+mask = result.outputs["mask"]
```

- Requires `medmlx-core` 0.3.1; extras install `nnunet-mlx` 0.9, `totalsegmentator-mlx` 0.3, `segresnet-mlx` 0.5, `mlx-reason-ct` 0.7, `mlx-generate-ctmr` 0.7, `mlxradiomics` 1.1, and matching minor releases of every other runtime.

## 0.9.1

Adds MuscleMap v1.4 (`musclemap`) to the `segment` and `all` extras to segment 113 muscle and bone structures in MRI and CT with automatic reviewed weight downloads and original image grids and anatomical IDs preserved. Set up and run it through the CLI, Python, or MCP:

```sh
medmlx setup musclemap
medmlx run musclemap --arg image_path=scan.nii.gz output_dir=musclemap-out
```

## 0.9.0

Removes `segresnet-brats` and requires [`segresnet-mlx` 0.4](https://github.com/MedMLX/segresnet-mlx/releases/tag/v0.4.0). Use `nnunet-brats2021` for BraTS brain tumor segmentation.

## 0.8.0

Raises the default `max_new_tokens` for `medgemma` from 256 to 2000 to match Google's MedGemma 1.5 model card, so longer answers continue instead of stopping at 256 tokens. Pass `max_new_tokens=256` to keep the previous limit.

## 0.7.0

Adds `tf32` and `bf16` precision modes for `sam3`, speeds up Reason-CT reports with lower peak memory, and updates the Reason-CT and SAM 3 runtimes.

### Highlights
- **Faster `sam3` precision modes and lower peak memory.** Adds `tf32` (M5 or later) and `bf16` alongside the `fp32` default, lowering declared peak memory from 12 GB to 5.4 GB. On an M5 Max, single-image runs take 0.48–0.53 of FP32 time in `tf32` and 0.74–0.76 in `bf16` with matching medical-image detections:

```sh
medmlx run sam3 --arg image_path=scan.png text_prompt=liver output_dir=out precision=tf32
```

- **Faster Reason-CT reports with less memory.** On an M5 Max with a LUNA16 chest CT, a full report takes 12.4 s instead of 17.9 s, and readiness declares a 12.5 GB peak instead of 14.5 GB.

### Fixes
- **Exact prompt formatting in `reason-ct-tools`.** Tool-use prompts now match NV-Reason-CT's processor token for token instead of sorting tool schema keys or escaping special characters, preventing unintended changes to model answers.
- **CLI setup hint in readiness output.** Readiness now suggests `medmlx setup` when weights are not cached instead of naming only the `prepare_model` MCP tool.

### Upgrade notes
- **Reason-CT default prompt and precision changes.** Promptless reports now use the NV-Reason-CT model card wording ("Write a structured abdominal CT report." instead of "write a structured abdomen CT report"). Reason-CT and the CT agent default to `bfloat16_fast`, and `float32` and `bfloat16_fp32` are removed.
- **`sam3` numerical parity and TF32 guard.** Float images in [0, 1] are converted to 8-bit as in upstream SAM 3 and attention rounding changed slightly, so outputs can shift slightly. Runs in processes started with `MLX_ENABLE_TF32=1` now error unless `precision=tf32` is requested.
- Requires [`mlx-reason-ct` 0.6](https://github.com/MedMLX/mlx-reason-ct/releases/tag/v0.6.0) and [`sam3-mlx` 0.3](https://github.com/MedMLX/sam3-mlx/releases/tag/v0.3.0).

## 0.5.0

Adds inline CLI arguments, multi-case cohort runs, detailed memory metrics, and much lower peak memory for CT and MR-Brain generation, while making memory checks advisory.

### Highlights
- **Inline CLI arguments in `medmlx run` and `medmlx readiness`.** Pass typed model arguments with `--arg` (or `KEY:=JSON` for lists and objects) using the names listed by `medmlx describe`. `--arguments FILE` still works, with `--arg` overriding its keys:

```sh
medmlx run mlx-segment-ct --arg image_path=ct.nii.gz output_dir=segment-ct
```

- **Batch cohort execution via `medmlx.start_cohort`.** Runs up to 256 cases through one loaded model (supported by `nnunet-liver`), reporting per-case results or errors and closing the model when finished or canceled.
- **Lower peak memory for CT and MR-Brain generation.** Through `mlx-generate-ctmr` 0.6.0 (M5 Max, MLX 0.32.4), peak MLX memory is 10.3 GiB for 256³ CT from a mask and 9.5 GiB for the default MR-Brain grid. Declared peaks drop from 30 GB and 26 GB to 11.1 GB and 10.2 GB.
- **Detailed `memory_metrics` on successful runs.** Reports worker peak RSS alongside MLX active, peak, and cache counters in bytes, while `measured_peak_memory_gb` keeps its MLX-only value.

### Fixes
- **Accurate label volumes for sheared affines and non-millimeter headers.** Output summaries now compute volumes from the image affine and declared spatial units instead of multiplying header voxel sizes as millimeters, fixing errors on sheared affines and files in meters or microns.
- **Stable live tracking in `memory_status`.** `memory_status` no longer drops an active run while its record is being written.

### Upgrade notes
- **Memory checks no longer block runs.** `run` and `start` now proceed even when a model exceeds available memory, and the `insufficient_memory` error code is removed. Readiness still reports peak estimates, available memory, and `fits`.
- **Updated nnU-Net rounding and MR contrast validation.** nnU-Net and TotalSegmentator labels can change at near-tie voxels to match nnU-Net 2.8.1 rounding. `mlx-generate-ctmr-mr` now rejects T2 and FLAIR; use `mlx-generate-ctmr-mr-brain` for those contrasts.
- Requires [`nnunet-mlx` 0.8](https://github.com/MedMLX/nnunet-mlx/releases/tag/v0.8.0), [`totalsegmentator-mlx` 0.2](https://github.com/MedMLX/totalsegmentator-mlx/releases/tag/v0.2.0), and [`mlx-generate-ctmr` 0.6](https://github.com/MedMLX/mlx-generate-ctmr/releases/tag/v0.6.0).

## 0.4.8

Fixes installation of the `all` and `vision` extras after 0.4.7 selected an obsolete MLXRadiomics development release. Both extras now install [`mlxradiomics` 1.0.0](https://github.com/MedMLX/mlx-radiomics/releases/tag/v1.0.0) or a compatible 1.0.x update.

## 0.4.7

Adds pre-run memory checks across most models, fixes MedGemma 4-bit checkpoint loading and `mlx-reason-ct` memory estimates, and updates `medsam2` slice propagation defaults.

### Highlights
- **Pre-run peak memory checks across models.** Most models now declare their peak memory (listed in the README) so `medmlx` refuses runs that will not fit before starting. Updated runtime releases also reduce memory use, speed up BioMedParse and MedSAM2, and harden output writing.

### Fixes
- **4-bit MedGemma checkpoint loading.** Documented 4-bit MedGemma 1.5 4B and MedGemma 4B folders contain one `model.safetensors` beside a two-shard index, causing 0.4.6 to fail with "Missing checkpoint shard"; the bridge now rejects a folder only when indexed shards are partially missing.
- **Accurate `mlx-reason-ct` memory estimate.** With [`mlx-reason-ct` 0.4.1](https://github.com/MedMLX/mlx-reason-ct/releases/tag/v0.4.1), declared peak memory drops from a stale 22.7 GB to 14.4 GB so chest and abdominal CT reports run on Macs with about 15 to 23 GB of free memory.

### Upgrade notes
- **`medsam2` stops tracking after 8 consecutive empty slices.** With [`medsam2-mlx` 0.3.0](https://github.com/MedMLX/medsam2-mlx/releases/tag/v0.3.0), propagation stops after 8 empty slices in each direction. Pass `"stop_after_empty": null` in the run arguments to track through the full volume as before.

## 0.4.6

Switches runtime extras to compatible minor-version ranges for easier upgrades and brings faster, lower-memory Reason-CT reports via `mlx-reason-ct` 0.4.0.

### Highlights
- **Minor-compatible runtime updates.** Extras now accept runtime updates up to the next minor version (such as `nnunet-mlx>=0.7.0,<0.8`) and `medmlx` accepts `medmlx-core>=0.2.6,<0.3`. Run `uv tool upgrade medmlx` to pick up new runtime patches, or pin exact versions in your lockfile.
- **Faster, lower-memory Reason-CT reports.** With [`mlx-reason-ct` 0.4.0](https://github.com/MedMLX/mlx-reason-ct/releases/tag/v0.4.0), a `float32` chest report takes about 0.6x the time on an M5 Max with identical text and bounded process memory. A faster `precision="bfloat16_fast"` mode is also available; its output text can differ from `float32`.

## 0.4.5

Updates nnU-Net and TotalSegmentator with faster 3D inference, 5-fold BraTS ensembling by default, standardized `mask` outputs, and safer output writing.

### Highlights
- **Faster 3D nnU-Net inference.** A full liver CT (AMOS22, M5 Max) runs in 466 s instead of 634 s with identical labels.

### Fixes
- **Safer TotalSegmentator probability output writing.** Outputs are staged privately and renamed into place so TotalSegmentator no longer writes probability outputs through an existing symlink. A dangling symlink at an output path counts as an existing file.

### Upgrade notes
- **Standardized nnU-Net output key to `mask`.** `nnunet-liver` and `nnunet-autopet` now return their label map under `mask` instead of `segmentation`, matching the other nnU-Net models.
- **`nnunet-brats2021` averages all five folds by default.** Pass `fold=0` for the previous single-fold result. Bundles downloaded before November 2 hold only fold 0; refresh them first:

```sh
medmlx setup nnunet-brats2021 --refresh
medmlx setup nnunet-autopet --refresh   # AutoPET's folds 1-4
```

- Updates the nnU-Net and TotalSegmentator runtimes to [`nnunet-mlx` 0.7.0](https://github.com/MedMLX/nnunet-mlx/releases/tag/v0.7.0) and [`totalsegmentator-mlx` 0.1.7](https://github.com/MedMLX/totalsegmentator-mlx/releases/tag/v0.1.7).

## 0.4.4

Fixes MedGemma's first run after 0.4.2 and 0.4.3 failed trying to install unavailable `med-vlm-mlx` 0.2.3 from PyPI. MedGemma now installs [`med-vlm-mlx` 0.3.3](https://github.com/MedMLX/med-vlm-mlx/releases/tag/v0.3.3) with HTTP server security fixes.

## 0.4.3

Cuts LesionDiffusion peak MLX memory on its reference 160×160×128 crop from 14.49 GB to 3.46 GB in source mode and from 5.14 GB to 3.29 GB in conditioned mode with bitwise-identical outputs by pinning `lesiondiffusion-mlx` 0.2.7. Its declared peak drops from 18.74 GB to 3.46 GB so the memory guard admits it on Macs with less free memory.

## 0.4.2

Adds offline cache inspection, streaming byte-level download progress for setup, and multi-model automatic weight resolution for workflows.

### Highlights
- **Offline cache inspection in `medmlx setup`.** Setup plans (`--plan`) report `cached` and `revision` without downloading weights, using `null` for weight-free and manual models. `medmlx_core.weights.cached_weights(model_id)` checks completed downloads with no network access, locks, or cache writes.
- **Byte-level download progress for CLI, Python, and MCP.** `medmlx setup --progress` streams downloaded bytes and totals on stderr as JSON lines alongside existing status lines. Python setup accepts `download_progress` for typed byte events, and MCP setup jobs include those events in their log tail.
- **Automatic multi-model weights for workflows.** Workflows declare `weights_from` to map weight arguments to model downloads, so `medmlx setup reason-ct-tools` prepares `mlx-reason-ct`, `lung-nodule`, and `medsam2` together. Omitted weight paths resolve to those caches, while explicit folder or checkpoint paths remain supported for the detector and MedSAM2.

### Upgrade notes
- Requires `medmlx-core` 0.2.6, along with the matching MedMLX runtime releases pinned by provider extras.
## 0.4.1

- Refresh provider extras to the current MedMLX package releases.
- Regenerate shared-runtime reference parameters from their seeds instead of
  storing them in Git, while keeping the recorded comparison outputs.

## 0.4.0

- Runners with configured assets obtain weights automatically when `weights_path` is omitted.
  They share `medmlx_core.weights.weights_dir(model_id)`, which downloads the
  published Hub repository or selected model files as ordinary cached files.
  Runners find their own files; explicit local weight folders remain supported.
  MedGemma, MRSegmentator and workflows with separately configured assets still
  require local paths.
- Completed downloads work offline. Interrupted downloads resume, concurrent
  callers share one download, and run details record the downloaded commit.
- Variants become separate model IDs. The package's bundle table, setup IDs,
  per-provider argument mappings and setup-time identity checks are removed.
- `medmlx setup --all` is an optional pre-download for installed models; manual
  asset requirements and partial completion exit nonzero. Individual supported
  pre-downloads return `weights_path` only.
- Weight-free models declare `requires_weights=False` and skip model downloads.
- `medmlx-core==0.2.5` is the common runtime dependency. Family requirements use
  the coordinated release versions, both in the source workspace and on PyPI.
- nnU-Net named models and FDG PET registration now live in their independent
  runtimes. MedMLX retains only its managed, isolated MedGemma bridge.
- `medmlx setup MODEL_ID --refresh` repairs or updates a managed weight folder.
- The managed MedGemma environment ignores caller project configuration, keeping
  its dependency graph separate from application overrides.
- Lung detection uses stable NumPy top-k by default. Custom selector libraries
  remain optional for reproducing the original tied-score selection order.
- The complete first-use workflow still requires compatible assets for models
  without automatic downloads.

## 0.3.2

- Model-family pins use the published provider versions compatible with
  `medmlx-core==0.2.4`. The `segment`, `generate`, `vision` and `all` extras
  can be installed from PyPI; model weights retain their separate terms.

- The provisional `medgemma` adapter can call an explicitly selected
  isolated MedVLM environment. They require local assets and preserve dependency
  pins, offline execution, overwrite protection and supervised cancellation.
  CPU bridge tests are not real-checkpoint or numerical qualification; see the
  [bridge contract](medvlm-bridge.md).
- `ready` remains a boolean with its existing provider/import plus Metal meaning.
  `runtime_ready` is an explicit alias. New clients should inspect `run_ready`:
  `false` means a known runtime, argument or path blocker; `null` means input and
  checkpoint contents remain unverified. No preflight result establishes a
  validated run. An importable runner or existing path is insufficient evidence.
- Readiness accepts one model's arguments for signature and local path checks.
  Parameter descriptions now expose provider prose, including wrapped argument
  groups and paragraphs naming arguments in backticks. Descriptions are not
  machine-validated constraints or independent qualification evidence.
- `segment`/`all` install SAM3 with video support; `generate`/`all` install
  NV-Reason-CT and the standalone FDG PET adapter. FDG synthesis requires an
  explicit tissue/scanner profile and matching CT/MAISI grids in mm. It has no
  learned weights or built-in physiological profile.
- `list_checkpoints` exposes five existing source references, including liver and
  AutoPET II research sources for the general nnU-Net provider. It does not add
  model IDs for those sources, download assets or claim checkpoint qualification.
- Jobs retain their server-session lifetime and cancellation behavior. Client
  registration and persistent filesystem access remain client configuration.

### MedGemma compatibility

The published `med-vlm-mlx` 0.2.2 package has no `medmlx.models` entry points.
Its declared dependency set cannot join this locked `all` environment:

| Dependency | MedVLM requirement | MedMLX all requirement |
| --- | --- | --- |
| MLX | `==0.32.3` | core `>=0.32.4,<0.33`; NV-Reason-CT `==0.32.4` |
| Hugging Face Hub | Transformers 5.19.0 requires `>=1.31.0,<3.0` | NV-Reason-CT 0.3.3 requires `==1.23.0` |
| Tokenizers | Transformers 5.19.0 requires `>=0.23.1,<0.24.0` | NV-Reason-CT 0.3.3 requires `==0.22.2` |

These conflicts come from declared/installed distribution metadata, not a failed
model inference. Changing the MedVLM MLX pin alone cannot resolve them. A shared
environment requires provider-owned dependency changes, validation of
MedGemma/Gemma3 on the selected versions, and NV-Reason-CT
regression checks for any Hub/tokenizer update. Only then can provider-owned MCP
entry points join the unified environment without dependency overrides. The
provisional separate-environment adapters avoid combining these dependency sets.

MedVLM's existing checkpoint smoke script uses real 4-bit checkpoints but a
synthetic solid-color image and at most 24 generated tokens. Passing that check
would establish loading and image-to-text execution only. Numerical parity and
medical task accuracy are separate claims. This MCP change does not run those
checkpoints, change the provider repositories or relax their version requirements.

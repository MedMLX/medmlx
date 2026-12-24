# Release notes

## Unreleased

- **Reason-CT review page removed.** `reason-ct-tools` no longer writes `review.html` or returns a `review` output. It still writes `report.txt`, `run.json` and one source-grid mask per segmented candidate; open the masks over the CT in any NIfTI viewer.
- **Size limits follow the Mac's memory.** NIfTI, DICOM, mask QC, previews, DICOM SEG export and the Reason-CT workflow used to reject inputs over fixed ceilings: 1 GiB decoded, 256 million voxels, 4096 DICOM files, 256 series, 2048 voxels or 2 m per CT axis, and a 4x resampling limit. They now share the `medmlx_core` memory budget, which is half of physical memory unless `MEDMLX_MAX_VOLUME_BYTES` sets it. Large whole-body CTs that the runtimes stream are no longer refused before inference. Checks for malformed files are unchanged.
- **ABC/2 volumes and the splenic index change.** ABC/2 in `measure` now follows Kothari: slices with at least 75% of the largest slice's area count fully, those with 25-75% count half and smaller slices are left out. It used to count every slice. The splenic index now multiplies craniocaudal length by the longest axial diameter and the axial diameter perpendicular to it, instead of the bounding box sides. Both are usually lower than before, so do not compare them with earlier results.
- **Faster liver, spleen and kidney measurements.** `measure` now runs only TotalSegmentator's organs network for these presets, instead of all five. Volumes can differ slightly from a full run, where the other networks can relabel organ voxels. On two CTs the liver differed by 0.03% and 0.3%. Pass `model_id="totalsegmentator"` for the full run.
- **`medmlx doctor`.** Checks Python, packages, Metal, memory, installed models and cached weights without running a model. The report contains no paths, device names or logs.
- **Nested DICOM exports.** `medmlx dicom-series --recursive`, `list_dicom_series(..., recursive=True)` and the MCP tool list every series below a folder and give each one's `folder`. `--dicom-dir` and MCP `dicom_dir` read subfolders too.
- **Warm sessions reuse DICOM conversions.** `open_session` converts a DICOM folder once and reuses the result until the folder's files change.
- **Run progress.** `medmlx run` shows download and stage progress in a terminal. Pass `--progress` to write it to stderr elsewhere, or read `ModelRun.progress()` in Python.
- **Tables in a terminal.** `run`, `describe`, `check` and `summarize` print tables in an interactive terminal. Piped output is still JSON, and `--format json` forces it.
- **The HTTP MCP server needs a token.** `medmlx serve --http` creates `~/.config/medmlx/mcp-http-token` on first start and refuses requests without it. The default port is now 8766. Re-register HTTP clients as shown in [MCP](mcp.md).
- **MCP waits and pages.** `get_job` waits up to 30 seconds by default; pass `wait_seconds: 0` to return at once. `model_readiness` without `model_ids` returns a summary and 15 models per page; pass `full: true` for all of them.
- **Workers stop with their server.** Killing the server or CLI now also stops the model run it started.
- **Setup separates manual weights.** `medmlx setup --all` lists models that need local weights under `manual` and no longer reports them as failures.
- **Clearer errors for damaged files.** Truncated or corrupt NIfTI files now raise `ValueError` with the file name.
- **Invalid `MEDMLX_MAX_RUNS` values are errors.** They used to be treated as 1.
- **Preflight matches the run.** `check_run` and MCP `check_run` now admit NIfTI inputs with the same header checks as the runtimes' reader, so an input reported ready is not rejected when the run reads it.
- **DICOM folders.** An unrelated large file in a DICOM folder no longer blocks conversion of a series in it. Folders are no longer limited to 4096 entries or 256 series.
- **Restricted MCP roots.** Staging no longer counts cloned files, which share disk blocks, against a fixed 2 GiB or 32 GiB limit. Copied files must fit in the free space of the staging volume.
- **Output processing.** The output worker's memory limit now follows the memory budget, and its timeout is 600 seconds rather than 120. Set `MEDMLX_OUTPUT_TIMEOUT_SECONDS` to change it.
- **Instance masks.** Masks declared as label maps, by artifact kind, label names or NIfTI label intent, accept every uint16 label value. Previously, a mask with more than 512 values was treated as an intensity image. An undeclared mask with more than 512 consecutive IDs on a majority background is also recognized.
- **Every connected component is reported.** `measure` with `per_component` used to return only the 100 largest components of a structure without saying so. It now returns all of them.
- **Direct DICOM folder inputs and automatic DICOM SEG export.** `medmlx run`, `medmlx.run()`, `medmlx check`, `medmlx cohort`, `open_session`, and MCP `run_model`/`run_cohort` accept DICOM series folders directly as image inputs (`image_path`, `input_path`, `image_paths`, `moving_path`, `fixed_path`), converting them in a temporary workspace and disambiguating multi-series folders with `series_uid`. Segmentation and workflow runs from DICOM automatically write `seg.dcm` beside the 3D mask and expose it under `outputs["dicom_seg"]` and `artifacts["dicom_seg"]` (with `kind="dicom_seg"`), skipping empty masks cleanly while keeping NIfTI inputs unchanged.
- **DICOM SEG export (`export-dicom-seg`).** Exports 3D NIfTI segmentation masks as bit-packed `BINARY` DICOM Segmentation (`.dcm`) files via `highdicom` across Python (`medmlx.export_dicom_seg`, `RunResult.export_dicom_seg`, `CaseResult.export_dicom_seg`), CLI (`medmlx export-dicom-seg`), and MCP (`export_dicom_seg`). Verifies exact physical voxel alignment across every slice's corners against classic single-frame or enhanced multi-frame source DICOM series without resampling, preserves display colors, assigns SNOMED CT category/type/laterality codes and explicit `MANUAL`/`SEMIAUTOMATIC`/`AUTOMATIC` provenance, and publishes atomically without overwriting existing files.
- **3D organ and lesion volumetry (`measure`).** Segments and measures exact 3D volume, linear diameters (RL x AP x SI, axial long and short axes, 3D maximum diameter), connected components and optional intensity statistics from a scan or an existing NIfTI mask. Presets cover prostate (with PSA density), kidneys (TKV and height-adjusted TKV), intracerebral hemorrhage (with per-focus ABC/2 reference), pleural and pericardial effusion (with right/left split), spleen and liver, with cohort and warm-session support.
- Requires `medmlx-core` 0.3.11.

## 0.14.0

Adds over 100 models, prepares and resumes cohorts from DICOM, and keeps models loaded between calls.

### Highlights
- **New models.** nnInteractive for point-, box-, scribble- and lasso-prompted 3D masks, BiomedCLIP for image-text matching, uniGradICON and multiGradICON for deformable registration, three more Merlin models, the 76 DKFZ nnU-Net Model Hub models, SIAM v4, and the TotalSegmentator MRI model with 25 subtasks.
- **Cohorts from DICOM.** `discover-cohort`, `prepare-cohort` and `qc-cohort` match each model's input channels to DICOM series and report missing channels before inference.
- **Resumable cohort runs.** `medmlx cohort` adds `--batch-size`, `--checkpoint-dir`, `--resume`, `--retry-failed`, `--csv` and `--progress`.
- **Warm sessions and training.** `open_session` keeps a model loaded across calls; `medmlx train` runs declared training entry points.
- **Find models by label and scan.** `medmlx models --output-label`, `--modality` and `medmlx scans --dicom-dir` match installed models to your labels and series.
- **Segment and measure.** The `segment-radiomics` workflow segments structures with TotalSegmentator and extracts ROI radiomics on the original CT.

### Fixes
- **Safer file handling over MCP.** Inputs are copied into the MedMLX root before a model reads them, and outputs appear only once fully written.
- **Cohort workers stay lean.** Workers that keep a model loaded no longer grow with each case: an eight-case SegResNet cohort used 4.85 GB instead of 6.01 GB.

### Runtime versions

| Extra | Runtimes |
| :--- | :--- |
| `segment` | `nnunet-mlx` 0.12, `totalsegmentator-mlx` 0.5, `nninteractive-mlx` 0.1, `medsam2-mlx` 0.6, `sam3-mlx` 0.5, `biomedparse-mlx` 0.4, `mlx-segment-ct` 0.5, `musclemap-mlx` 0.5, `segresnet-mlx` 0.7, `swin-unetr-mlx` 0.5, `unest-mlx` 0.5, `synthseg-mlx` 0.6, `flexray-mlx` 0.4, `flexible-unet-mlx` 0.4.2 |
| `generate` | `mlx-reason-ct` 0.10, `mlx-generate-ctmr` 0.9, `lesiondiffusion-mlx` 0.5, `fdg-pet-ct-mlx` 0.6 |
| `vision` | `merlin-mlx` 0.2, `biomedclip-mlx` 0.1, `unigradicon-mlx` 0.1, `lung-nodule-mlx` 0.4, `radimagenet-mlx` 0.5, `mlxradiomics` 1.4 |

### Upgrade notes
- **MedGemma moved to `med-vlm-mlx`.** The bundled adapter is removed; install it alongside medmlx:
  ```sh
  uv tool install --python 3.13 "medmlx[mcp]" --with "med-vlm-mlx>=0.6.0"
  ```
- **`start_cohort` returns `CohortRun` instead of `ModelRun`.** `wait()` returns the same `RunResult`, and `preparation` is now optional.
- **Reason-CT needs `mlx-reason-ct` 0.10.** The CT workflow passes the scan to each call and reports an older version as not ready.
- **`uv` is no longer a dependency.**
- Requires [`medmlx-core` 0.3.8](https://github.com/MedMLX/medmlx/releases/tag/core-v0.3.8).

## 0.13.1

The `segment` and `all` extras now install [MuscleMap 0.4.0](https://github.com/MedMLX/musclemap-mlx/releases/tag/v0.4.0). Its faster float16 default uses more memory and can change masks slightly. Pass `precision=source-fp32` for the previous precision.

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

Adds MuscleMap v1.4 (`musclemap`) to the `segment` and `all` extras. It segments 113 muscle and bone structures in MRI and CT on the input grid and downloads its weights automatically.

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
- **`tf32` and `bf16` precision modes for `sam3`.** `tf32` needs an M5 or later, and `fp32` stays the default. On an M5 Max, a single-image run takes 0.48–0.53 of the `fp32` time in `tf32` and 0.74–0.76 in `bf16`, with matching detections on medical images:

```sh
medmlx run sam3 --arg image_path=scan.png text_prompt=liver output_dir=out precision=tf32
```

### Performance

| | 0.5.0 | 0.7.0 |
| --- | ---: | ---: |
| Reason-CT full report, LUNA16 chest CT, M5 Max | 17.9 s | 12.4 s |
| Reason-CT declared peak memory | 14.5 GB | 12.5 GB |
| `sam3` declared peak memory | 12 GB | 5.4 GB |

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
- **Detailed `memory_metrics` on successful runs.** Reports worker peak RSS alongside MLX active, peak, and cache counters in bytes, while `measured_peak_memory_gb` keeps its MLX-only value.

### Performance

| Declared peak memory | 0.4.8 | 0.5.0 |
| --- | ---: | ---: |
| `mlx-generate-ctmr-ct`, 256³ CT from a mask | 30 GB | 11.1 GB |
| `mlx-generate-ctmr-mr-brain`, default grid | 26 GB | 10.2 GB |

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
- **4-bit MedGemma checkpoints load again.** 0.4.6 refused the documented 4-bit MedGemma 1.5 4B and MedGemma 4B folders with "Missing checkpoint shard".
- **Accurate Reason-CT memory estimate.** [`mlx-reason-ct` 0.4.1](https://github.com/MedMLX/mlx-reason-ct/releases/tag/v0.4.1) declares a 14.5 GB peak in place of a stale 22.7 GB, so `medmlx` no longer refuses chest and abdominal CT reports on Macs with about 15 to 23 GB of free memory.

### Upgrade notes
- **`medsam2` stops after 8 empty slices.** With [`medsam2-mlx` 0.3.0](https://github.com/MedMLX/medsam2-mlx/releases/tag/v0.3.0), propagation stops after 8 consecutive empty slices in each direction. To track through the full volume as before, add this to the run arguments:

  ```json
  "stop_after_empty": null
  ```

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

Cuts LesionDiffusion's peak memory with [`lesiondiffusion-mlx` 0.2.7](https://github.com/MedMLX/lesiondiffusion-mlx/releases/tag/v0.2.7), so `medmlx` runs it on Macs with less free memory. Outputs are bitwise identical.

| 160×160×128 crop | 0.4.2 | 0.4.3 |
| --- | ---: | ---: |
| Peak MLX memory, source mode | 14.49 GB | 3.46 GB |
| Peak MLX memory, conditioned mode | 5.14 GB | 3.29 GB |
| Declared peak | 18.74 GB | 3.46 GB |

## 0.4.2

`medmlx` is one Python API, command line, and MCP server for medical imaging models on Apple Silicon Macs. It installs and runs TotalSegmentator, nnU-Net, MedSAM2, SynthSeg, and other models through their own MLX runtimes, and downloads model weights on first use.

### Install

```sh
uv tool install --python 3.13 "medmlx[all,mcp]"
```

See the [README](https://github.com/MedMLX/medmlx/blob/v0.4.2/README.md), [weights and readiness](https://github.com/MedMLX/medmlx/blob/v0.4.2/docs/setup.md), and [MCP setup](https://github.com/MedMLX/medmlx/blob/v0.4.2/docs/mcp.md).

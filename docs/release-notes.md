# Release notes

## Unreleased

## 0.13.1

The `segment` and `all` extras now install [MuscleMap 0.4.0](https://github.com/MedMLX/musclemap-mlx/releases/tag/v0.4.0). Its faster float16 default uses more memory and can change masks slightly. Pass `precision=source-fp32` for the previous precision.

## 0.13.0

### New

**The `segment` and `all` extras now use [nnunet-mlx 0.11](https://github.com/MedMLX/nnunet-mlx/releases/tag/v0.11.0) and [totalsegmentator-mlx 0.4.2](https://github.com/MedMLX/totalsegmentator-mlx/releases/tag/v0.4.2).** `nnunet-mlx` 0.11 adds native MLX nnU-Net training with warm-start and resume, and requires [`medmlx-core` 0.3.3](https://github.com/MedMLX/medmlx/releases/tag/core-v0.3.3).

**Model declarations accept an optional `train` entry point and the `correspondence` task.** Model discovery, `describe_model()`, and `list_models()` expose `train` when a runtime declares one.

## 0.12.0

The `vision` and `all` extras now use [MLX-Radiomics 1.3](https://github.com/MedMLX/mlx-radiomics/releases/tag/v1.3.0). Radiomics 1.3.0 adds ten 3D ROI moment invariants and connected-lesion extraction in its Python API, and changes some numerical results for existing features and filters.

## 0.11.0

### Breaking changes

**Requires [`mlx-reason-ct` 0.9](https://github.com/MedMLX/mlx-reason-ct/releases/tag/v0.9.0).**
`mlx-reason-ct` answers run to 1,024 tokens by default instead of 512, and
`mlx_reason_ct.load_model` takes `prefill_reuse` in place of `reuse_prefix`.

**`medmlx.run` and `start` take the runner's arguments as keywords.** The
`arguments=` dict is gone, and `root` is now reserved: no runner may name a
parameter `root`.

```diff
-medmlx.run("mlx-segment-ct", arguments={"image_path": "ct.nii.gz", "output_dir": "seg"})
+medmlx.run("mlx-segment-ct", image_path="ct.nii.gz", output_dir="seg")
```

**`medmlx run` takes `KEY=VALUE` pairs after the model ID, without `--arg`.**
`KEY:=JSON` and `--arguments FILE` work as before.

```diff
-medmlx run mlx-segment-ct --arg image_path=ct.nii.gz output_dir=seg
+medmlx run mlx-segment-ct image_path=ct.nii.gz output_dir=seg
```

**Checking one run moved from readiness to `check`.** `model_readiness(model_ids)`,
`medmlx readiness` and the `model_readiness` MCP tool now only check that models
are installed and Metal works. The new `medmlx.check_run(model_id, **arguments)`,
`medmlx check MODEL_ID KEY=VALUE ...` and `check_run` MCP tool check one run's
arguments, paths, weights and NIfTI headers. Rows no longer carry `ready` (use
`runtime_ready`), `inputs_validated` or `weights_validated`.

```diff
-medmlx readiness mlx-segment-ct --arg image_path=ct.nii.gz output_dir=seg
+medmlx check mlx-segment-ct image_path=ct.nii.gz output_dir=seg
```

**Several models renamed a mask argument or their `precision` values.** Masks are
named for their role, and `precision` values read `<arithmetic>-<dtype>`.
`totalsegmentator` reports `source-fp32` in `details["precision"]`.

| Model | Before | Now |
| :--- | :--- | :--- |
| `fdg-pet-ct`, `mlx-generate-ctmr-ct` | `mask_path` | `label_map_path` |
| `medsam2` | `mask_path`, also as a `prompts` key | `prompt_mask_path` |
| `segresnet-renal-cect` | `precision="torch-order-fp32"` | `precision="source-fp32"` |
| `nnunet-*`, `mrsegmentator`, `siam` | `precision="native"`, `"torch-order-fp32"` | `precision="fast-fp32"`, `"source-fp32"` |
| `mlx-reason-ct` | `precision="bfloat16_fast"`, `"bfloat16"` | `precision="fast-bf16"`, `"source-bf16"` |
| `mlx-generate-ctmr-ct`, `-mr`, `-mr-brain` | `precision="fast"`, `"source"` | `precision="fast-fp32"`, `"source-fp32"` |

**The `prepare_model` MCP tool is now `setup_model`.** It matches `medmlx.setup_model`
and `medmlx setup`; its argument and job result are unchanged.

```diff
-prepare_model {"model_id": "lung-nodule"}
+setup_model {"model_id": "lung-nodule"}
```

**`medmlx checkpoints` takes the model ID as a positional argument.**

```diff
-medmlx checkpoints --model-id nnunet-autopet
+medmlx checkpoints nnunet-autopet
```

**`medmlx setup` reports a failure on stderr, like every other command.** It printed
`{"error": ...}` on stdout; now stdout stays empty and stderr reads
`medmlx: <message>`, still with exit status 1. `medmlx setup --all` keeps its per-model
`errors` in the JSON result.

**`summarize_output` and `preview_output` no longer take `job_id` or `jobs`.** Name a
run's labels with `result.summarize(role)` and `result.preview(role)` instead. The MCP
tools keep their `job_id` argument.

```diff
-medmlx.summarize_output("segment-ct/mask.nii.gz", job_id=job_id, jobs=jobs)
+result.summarize("mask")
```

### Fixes

**`medmlx run` no longer fails for runtimes whose signatures name type-only imports.**
The CLI evaluated every annotation of the runner, including ones a runtime imports
only for type checking, so `medmlx run biomedparse-v2` stopped with
`NameError: name 'PathLike' is not defined`. It now evaluates only the annotations
of the arguments given on the command line.

**`mlx-generate-ctmr-ct` downloads the files learned paired CT needs.** The pinned
weights revision predated `ct/configs/label_dict_124_to_132.json` and
`ct/datasets/all_anatomy_size_conditions.json`, so `anatomy` runs stopped asking for
`mask_label_dict_path`. The new revision has the same model weights; existing caches
keep them and fetch only the two files.

**`flexray` downloads all five ensemble members.** The pinned weights revision held
only the `flux0375` flagship, so `ensemble=True` needed a separate upstream snapshot.
The new revision adds the other four members (2.0 GB in total). The flagship is
unchanged; existing caches keep it and fetch the four new members on the next run.

**The MCP smoke walkthrough runs as written.** It passed `labels_path` instead of
`label_map_path` and read the PET from `outputs["pet"]` instead of `outputs["image"]`.

**Readiness sees the weights `reason-ct-tools` uses.** It looked for a cache under the
workflow's own ID, so it always said the weights would be downloaded and never
returned `run_ready=true`, even when `medmlx setup reason-ct-tools` had cached all
three models. It now checks each model in `weights_from`, and weight folders passed
as arguments are no longer listed as unchecked inputs.

**Setting up `reason-ct-tools` reports download bytes.** `medmlx setup --progress`,
`setup_model(download_progress=...)` and the `setup_model` MCP job printed only
status lines for workflows; byte events now arrive for each model they download.

**Python calls that take `root` expand `~` in it, as readiness does.**
`medmlx.run`, `start` and `start_cohort` refused `root="~/medmlx-work"` as a missing
directory, and `summarize_output`, `preview_output`, `list_dicom_series` and
`convert_dicom` looked for a folder literally named `~` in the current directory.

**`reason-ct-tools` no longer fails when its interpretation runs past 512 tokens.** Its
`max_new_tokens` default is now 1024. On a LUNA16 chest CT the interpretation needed 813
tokens, so the run stopped as incomplete after detection and segmentation had finished.

**`summarize_output` and `preview_output` raise `ValueError` for a file that is not
NIfTI.** A PNG or `.npy` mask, such as the ones `flexray` and `sam3` write, raised
nibabel's `ImageFileError` instead of the documented error.

### New

**Model declarations can omit `run`.** It defaults to the `run` function of the
module the `medmlx.models` entry point names; `workflow` declarations still give it.

**Run results summarize and preview their own outputs.** `result.summarize("mask")`
and `result.preview("mask")` on a `RunResult` or a cohort's `CaseResult` name labels
from that run's `artifacts` and resolve relative paths against the run's `root`.

**`medmlx_core.ModelDeclaration` types a `MODEL` declaration.** Annotating
`MODEL: ModelDeclaration` lets a type checker catch a misspelled or mistyped field
that discovery would only report at runtime.

**`segresnet-renal-cect`, `totalsegmentator`, `musclemap` and `fdg-pet-ct` read NIfTI
headers in meters or microns.** They convert them to millimeters; the previous
releases rejected them.

### Faster

**`reason-ct-tools` decisions take about 2 s instead of 12 s.** Measured on an M5 Max
for the decisions after the first, on a LUNA16 chest CT with two segmented candidates.
The workflow keeps the CT's decoder state between decisions with `mlx-reason-ct` 0.8's
`prefill_reuse="fast"`, and reads the tool calls that release parses instead of
parsing `report.txt` itself.

### Requirements

Requires `medmlx-core` 0.3.2. The extras install the runtime releases built on it:
[`nnunet-mlx` 0.10](https://github.com/MedMLX/nnunet-mlx/releases/tag/v0.10.0),
[`totalsegmentator-mlx` 0.4](https://github.com/MedMLX/totalsegmentator-mlx/releases/tag/v0.4.0),
[`segresnet-mlx` 0.6](https://github.com/MedMLX/segresnet-mlx/releases/tag/v0.6.0),
[`mlx-generate-ctmr` 0.8](https://github.com/MedMLX/mlx-generate-ctmr/releases/tag/v0.8.0),
`mlxradiomics` 1.2, and the matching minor releases of every other runtime.

## 0.10.0

### Breaking changes

**Every model runs through one function named `run`, and runtimes that use
other names are not discovered.** `run_ct`, `renal_cect` and the per-backbone
RadImageNet functions are gone. Each runtime exports `run` from the package root
and lists the same arguments in `medmlx describe`. This needs `medmlx-core` 0.3
and the runtime releases built on it.

```diff
-from totalsegmentator_mlx.medmlx import run
+from totalsegmentator_mlx import run
-from radimagenet_mlx.medmlx import resnet50
+from radimagenet_mlx import run   # run(model="radimagenet-resnet50", ...)
-from nnunet_mlx.named_models import liver
+from nnunet_mlx.named_models.liver import run
```

**Several arguments are renamed to the shared names.** Multi-image models take
`image_paths` as a map from channel name to file, so channel order can no longer
be swapped by mistake.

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

**`weights_path` is always a folder.** Passing the weights file itself is refused;
pass the folder that holds it. MedSAM2 picks another checkpoint in that folder with
`checkpoint="MedSAM2_latest.safetensors"`.

**Output roles name their content.**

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

**Single-mask runtimes write `mask` files directly in `output_dir`.** Other output
file names are unchanged.

| Model | Before | Now |
| --- | --- | --- |
| `swin-unetr` | `<image>/<image>_trans.nii.gz` | `mask.nii.gz` |
| `flexible-unet` | `<image>/<image>_trans.png` | `mask.png` |
| `segresnet-renal-cect` | `<bundle>_mask.nii.gz` | `mask.nii.gz` |
| `medsam2` | `medsam2_mask.nii.gz`, `medsam2_overlay.png` | `mask.nii.gz`, `preview.png` |
| `mlx-segment-ct`, `mlx-segment-ctmr` | `mlx_segment_ct_mask.nii.gz` | `mask.nii.gz` |

**Loaded-model reuse uses `load_model`.** Cohorts of `nnunet-liver`,
`totalsegmentator`, `flexible-unet` and the RadImageNet models load the model once
through the runtime's `load_model`; `prepare`, `PreparedModel`, `FeatureSession`
and `prepare_liver` are removed. `mlx_reason_ct.load_model(image_path=...)` keeps
one CT encoded for follow-up questions, which are now passed explicitly as
`history`. LesionDiffusion's repeated draws on one CT and lesion mask use
`lesiondiffusion_mlx.load_model()` in place of `generate(prepared=PreparedGeneration())`.

**`medmlx.run()` and `ModelRun.wait()` return a `RunResult`.** It holds the
checked `outputs` and `artifacts` by role, the runtime's `details`, the raw
`result` and the final `job`, so callers no longer read `job["result"]["outputs"]`.
A cohort's cases come back as `RunResult.cases`, one `CaseResult` per case.

```diff
 result = medmlx.run("nnunet-liver", arguments={"image_path": "ct.nii.gz", "output_dir": "out"})
-mask = result["result"]["outputs"]["mask"]
+mask = result.outputs["mask"]
```

### Requirements

Requires `medmlx-core` 0.3.1. The extras install the runtime releases built on it:
`nnunet-mlx` 0.9, `totalsegmentator-mlx` 0.3, `segresnet-mlx` 0.5,
`mlx-reason-ct` and `mlx-generate-ctmr` 0.7, `mlxradiomics` 1.1, and the matching
minor releases of every other runtime.

## 0.9.1

Adds MuscleMap v1.4 to the `segment` and `all` extras. `musclemap` segments
113 muscle and bone structures in MRI and CT, downloads its reviewed weights
automatically and restores the original image grid and anatomical IDs.

```sh
medmlx setup musclemap
medmlx run musclemap --arg image_path=scan.nii.gz output_dir=musclemap-out
```

## 0.9.0

### Breaking changes

**`segresnet-brats` is removed, and `medmlx` requires [`segresnet-mlx` 0.4](https://github.com/MedMLX/segresnet-mlx/releases/tag/v0.4.0).** Use `nnunet-brats2021` for BraTS brain tumor segmentation. `segresnet-renal-cect` is unchanged.

## 0.8.0

### Breaking changes

**MedGemma answers can run to 2000 new tokens by default, up from 256.** The `medgemma` default for `max_new_tokens` now follows Google's MedGemma 1.5 model card, which uses 2000 in its examples, and matches `mc-medgemma` 0.2.0 on CUDA. Answers that ended on their own before 256 tokens are unchanged; longer answers continue instead of stopping at 256. Pass `max_new_tokens=256` to keep the old limit.

## 0.7.0

### Breaking changes

**Requires [`mlx-reason-ct` 0.6](https://github.com/MedMLX/mlx-reason-ct/releases/tag/v0.6.0).** Reports generated without a prompt change, because the request now uses the NV-Reason-CT model card's wording ("Write a structured abdominal CT report." instead of "write a structured abdomen CT report"). Reason-CT runs in `bfloat16_fast` by default and the `float32` and `bfloat16_fp32` profiles are removed; the CT agent now uses that default instead of `float32`.

**Requires [`sam3-mlx` 0.3](https://github.com/MedMLX/sam3-mlx/releases/tag/v0.3.0).** `sam3` results can change slightly: float images in [0, 1] are converted to 8-bit as upstream SAM 3 does, and attention arithmetic changed at FP32 rounding level. A `sam3` run in a process started with `MLX_ENABLE_TF32=1` now stops with an error unless it asks for `precision=tf32`.

### New

**`sam3` takes `precision`: `fp32` (default), `tf32` or `bf16`.** On an M5 Max, one image with one text prompt took 0.48-0.53 of the FP32 time with `tf32` (M5 or later) and 0.74-0.76 with `bf16`, with the same detections as upstream on sam3-mlx's medical test images. Its declared peak is now 5.4 GB instead of 12 GB.

```sh
medmlx run sam3 --arg image_path=scan.png text_prompt=liver output_dir=out precision=tf32
```

### Fixes

**`reason-ct-tools` prompts match NV-Reason-CT's processor token for token.** `mlx-reason-ct` 0.4.x sorted tool schema keys and escaped `<`, `>`, `&` and `'`, which could change the model's answer.

**Readiness names `medmlx setup` when a model's weights are not cached.** It used to name only the `prepare_model` MCP tool.

### Faster

**Reason-CT reports take less time and memory.** On an M5 Max with a LUNA16 chest CT, a full report takes 12.4 s instead of 17.9 s, and readiness declares a 12.5 GB peak instead of 14.5 GB.

## 0.5.0

### Breaking changes

**Memory no longer refuses a run.** Readiness still reports a model's peak, the available memory and `fits`, and adds a reason when the model does not fit, but `run` and `start` go ahead either way. The `insufficient_memory` error code is gone.

**Requires [`nnunet-mlx` 0.8](https://github.com/MedMLX/nnunet-mlx/releases/tag/v0.8.0), [`totalsegmentator-mlx` 0.2](https://github.com/MedMLX/totalsegmentator-mlx/releases/tag/v0.2.0) and [`mlx-generate-ctmr` 0.6](https://github.com/MedMLX/mlx-generate-ctmr/releases/tag/v0.6.0).** nnU-Net and TotalSegmentator labels can change at voxels where two classes nearly tie, because restoration now rounds as nnU-Net 2.8.1 does. `mlx-generate-ctmr-mr` now rejects T2 and FLAIR; use `mlx-generate-ctmr-mr-brain` for those contrasts.

### New

**`medmlx run` and `medmlx readiness` take a model's arguments on the command line.** `--arg` accepts the names `medmlx describe` lists, converts each value to its declared type, and takes lists and objects as `KEY:=JSON`. `--arguments FILE` still works, and `--arg` overrides its keys.

```sh
medmlx run mlx-segment-ct --arg image_path=ct.nii.gz output_dir=segment-ct
```

**`medmlx.start_cohort` runs up to 256 cases through one loaded model.** Each case reports its own result or error, and the model is closed when the cohort finishes or is cancelled. `nnunet-liver` supports it.

**Successful runs report `memory_metrics`.** They give the worker's peak RSS and MLX active, peak and cache counters in bytes; `measured_peak_memory_gb` keeps its MLX-only meaning.

**Automatic weight bundles are pinned to the revisions documented by each runtime's latest release, including their Hugging Face model cards.** SAM 3 keeps its existing pin, and unlisted model IDs still resolve `MedMLX/<model_id>` at `main` on first use. The nnU-Net pins keep these `dataset.json` foreground labels (background is 0):

| Model ID | Weight revision and label source | Labels |
| --- | --- | --- |
| `nnunet-autopet` | [459d23802ae289be0f6539d40ca70c7facb1a9de](https://huggingface.co/MedMLX/nnunet-autopet-mlx/blob/459d23802ae289be0f6539d40ca70c7facb1a9de/dataset.json) | 1 tumor |
| `nnunet-brats2021` | [7632a1f3c74d350eb6f2daeb35b43b75ef7601bd](https://huggingface.co/MedMLX/nnunet-brats-mlx/blob/7632a1f3c74d350eb6f2daeb35b43b75ef7601bd/dataset.json) | 1 edema, 2 nonenhancing, 3 empty, 4 enhancing |
| `nnunet-liver` | [574a9c601b9b1a9e906ce985fbd46b106c5b7caa](https://huggingface.co/MedMLX/nnunet-liver-mlx/blob/574a9c601b9b1a9e906ce985fbd46b106c5b7caa/dataset.json) | 1 liver, 2 cancer |
| `nnunet-pancreas` | [b2d5f14bb31f9793e3d9ab2c24096427eea983ae](https://huggingface.co/MedMLX/nnunet-pancreas-mlx/blob/b2d5f14bb31f9793e3d9ab2c24096427eea983ae/dataset.json) | 1 pancreas, 2 cancer |

**Automatic weight setup reuses verified cached files instead of downloading them again.** Unmarked or outdated caches are checked against the selected Hub commit's LFS SHA-256 or Git blob hashes; verified files are kept, including files from the older top-level layout, which are copied into the current layout. Only missing or mismatched files are downloaded. `cached_weights` stays offline and read-only, and `refresh=True` still forces a download.

### Fixes

**Output summaries compute label volumes from the image affine and honor declared spatial units.** Volumes were the product of header voxel sizes, assuming millimetres, which overstated them for sheared affines and was wrong for files in metres or microns.

**`memory_status` no longer drops a live run while its record is being written.**

### Lower memory

**Generation peaks at 10.3 GiB for CT from a mask and 9.5 GiB for MR-Brain**, through `mlx-generate-ctmr` 0.6.0, measured at 256³ CT and the default MR-Brain grid on an M5 Max with MLX 0.32.4. Readiness now declares 11.1 GB and 10.2 GB for these models, down from 30 GB and 26 GB.

## 0.4.8

Fixes installation of the `all` and `vision` extras, which selected the obsolete
MLXRadiomics development release in 0.4.7. These extras now install
[`mlxradiomics` 1.0.0](https://github.com/MedMLX/mlx-radiomics/releases/tag/v1.0.0)
or a compatible 1.0.x update.

## 0.4.7

### Breaking changes

**`medsam2` propagation stops after 8 consecutive empty slices in each direction,
with [`medsam2-mlx`
0.3.0](https://github.com/MedMLX/medsam2-mlx/releases/tag/v0.3.0).** Pass
`"stop_after_empty": null` in the run arguments to track through the whole volume as
before.

### Fixes

**MedGemma runs from the documented 4-bit MedGemma 1.5 4B and MedGemma 4B
checkpoints.** Their folders hold one `model.safetensors` beside an index naming two
shards, so 0.4.6 refused them with "Missing checkpoint shard". The bridge now
refuses only a folder where some indexed shards are present and others are missing.

**`mlx-reason-ct` is no longer refused on Macs with about 15 to 23 GB of free
memory, with [`mlx-reason-ct`
0.4.1](https://github.com/MedMLX/mlx-reason-ct/releases/tag/v0.4.1).** It declared a
stale 22.7 GB peak; a chest or abdominal CT report peaks at 14.4 GB.

### New

**Most models now declare their peak memory, so `medmlx` refuses a run that would
not fit before it starts.** The README lists every model's peak. The runtime
releases also add memory reductions, faster BioMedParse and MedSAM2 runs, and safer
output writing; see each runtime's release notes.


## 0.4.6

### New

**Runtime updates now reach `medmlx` users without a new `medmlx` release.** Each
extra accepts later releases of a runtime up to its next minor version, such as
`nnunet-mlx>=0.7.0,<0.8`, instead of one exact version, and `medmlx` accepts
`medmlx-core>=0.2.6,<0.3`. Run `uv tool upgrade medmlx` to pick up new runtime
releases; pin exact versions in your own lockfile to hold a set fixed.

### Faster

**Reason-CT is faster and uses less memory with [`mlx-reason-ct`
0.4.0](https://github.com/MedMLX/mlx-reason-ct/releases/tag/v0.4.0).** A `float32`
chest report takes about 0.6x the time on an M5 Max with identical text, and
one-shot reports no longer balloon process memory. The new
`precision="bfloat16_fast"` is faster still, but its text can differ from
`float32`.

## 0.4.5

Updates the nnU-Net and TotalSegmentator models to
[`nnunet-mlx` 0.7.0](https://github.com/MedMLX/nnunet-mlx/releases/tag/v0.7.0) and
[`totalsegmentator-mlx` 0.1.7](https://github.com/MedMLX/totalsegmentator-mlx/releases/tag/v0.1.7).

### Breaking changes

**nnU-Net runs return the label map as `mask`.** `nnunet-liver` and
`nnunet-autopet` returned it as `segmentation`; the other nnU-Net models already
used `mask`.

**`nnunet-brats2021` averages all five released folds by default.** Pass
`fold=0` for the old result. Downloads from before November 2 hold only fold 0,
so refresh them first:

```sh
medmlx setup nnunet-brats2021 --refresh
medmlx setup nnunet-autopet --refresh   # AutoPET's folds 1-4
```

### Fixes

**TotalSegmentator no longer writes probability outputs through an existing
symlink.** Outputs are staged privately and renamed into place, and a dangling
symlink at an output path counts as an existing file.

### Faster

**Native 3-D nnU-Net inference is faster.** A full liver CT (AMOS22, M5 Max)
takes 466 s instead of 634 s, with identical labels.

## 0.4.4

Fixes MedGemma's first run, which failed in 0.4.2 and 0.4.3 because they tried
to install `med-vlm-mlx` 0.2.3, a version that isn't on PyPI. MedGemma now uses
[`med-vlm-mlx` 0.3.3](https://github.com/MedMLX/med-vlm-mlx/releases/tag/v0.3.3),
which also adds security fixes to its HTTP server.

## 0.4.3

- Pins `lesiondiffusion-mlx` 0.2.7. On its reference 160×160×128 crop, peak MLX
  memory falls from 14.49 GB to 3.46 GB in source mode and from 5.14 GB to 3.29 GB
  in conditioned mode, with bitwise-identical outputs. Its declared
  `peak_memory_gb` falls from 18.74 to 3.46, so the memory guard admits it on Macs
  with less free memory.
- Otherwise identical to 0.4.2, and still requires `medmlx-core` 0.2.6.

## 0.4.2

- Requires `medmlx-core` 0.2.6. Provider extras pin the current MedMLX runtime
  releases, which also require `medmlx-core` 0.2.6.
- 48-channel full-resolution convolutions use 24-column tiles.
- `medmlx setup` and `medmlx setup MODEL_ID --plan` report `cached` and `revision`
  without downloading weights. Weight-free and manual models report `null` for both.
- `medmlx_core.weights.cached_weights(model_id)` checks completed downloads
  without network access, locks or cache writes.
- `medmlx setup --progress` reports downloaded bytes and totals on stderr as
  JSON lines. Status messages keep their existing format.
- Python setup calls accept `download_progress` for typed byte events. MCP setup
  jobs include these events in their log tail.
- Workflows declare `weights_from`, mapping each weight argument to the model
  whose automatic weights it uses. `reason-ct-tools` uses `mlx-reason-ct`,
  `lung-nodule` and `medsam2`: omitted weight paths resolve to those models'
  downloads, and `medmlx setup reason-ct-tools` prepares all three. Setup plans
  list them in `weights_from`. Explicit paths are still used as given, and the
  detector and MedSAM2 paths may be a model folder or its checkpoint file.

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

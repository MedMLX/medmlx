# Declaring a model

A model package declares each model as an entry point in the `medmlx.models` group. The entry point names a mapping, or a callable that returns one. The package does not import this server.

```toml
[project.entry-points."medmlx.models"]
totalsegmentator = "totalsegmentator_mlx.medmlx:MODEL"
```

```python
from medmlx_core import ModelDeclaration

MODEL: ModelDeclaration = {
    "id": "totalsegmentator",                            # lowercase letters, digits, ".", "_", "-"
    "label": "TotalSegmentator",
    "task": "segmentation",
    "readiness": "totalsegmentator_mlx.medmlx:readiness",  # optional, module:function
    "summary": "Whole-body CT segmentation.",  # optional
}
```

The `ModelDeclaration` annotation lets your type checker catch a misspelled or
mistyped field before discovery reports it at runtime.

The runner is the `run` function of the module the entry point names, here
`totalsegmentator_mlx.medmlx:run`. Give `run` explicitly only when the function
lives in another module. `run` receives JSON keyword arguments and returns a
JSON-compatible dictionary.
Convert paths to strings and arrays to lists; non-finite numbers are rejected.
Exceptions fail the job and send their type and message to the client.

Document units, coordinates, accepted values and errors in the runner docstring.
`describe_model` uses Google-style `Args` entries for parameter descriptions,
or introductory paragraphs that name arguments in backticks. The full docstring
is returned as `instructions`.

| Optional field | Purpose |
| --- | --- |
| `run` | `module:function` of the runner, always named `run`. Defaults to the entry point module's `run`; `workflow` declarations must give it. |
| `readiness` | No-argument function returning `ready`, `reason` and `setup_hint`. Keep it cheap; MedMLX adds the Metal check. Without it, only runner imports are checked. |
| `validate_arguments` | Optional `module:function` called by `medmlx check` with the runner's bound keyword arguments, including defaults. Check argument combinations without file I/O or model loading. Raise `ValueError` for invalid input. |
| `train` | Trainer entry point for `medmlx train`. The supervisor supplies `progress(**fields)` and `stop_requested()`. The trainer owns checkpointing and resume behavior. |
| `requires_weights` | Defaults to `True`; set to `False` for weight-free runtimes. |
| `setup_supported` | Defaults to `True`; set to `False` when assets must be supplied manually. |
| `missing_cached_files` | Optional `module:function`, called with the bound runner arguments as `arguments=`. Return a tuple of missing weight filenames for this request, or an empty tuple when all required files are present. Check the supplied `weights_path` or the cache without downloading. |
| `labels` | Integer label names, such as `{"1": "spleen"}`, for output summaries. |
| `input_requirements` | [Image combinations](#image-combinations) accepted by the runner. |
| `example_arguments` | One runnable argument object. |
| `estimate_peak_bytes` | Optional `module:function` for `check`. Receives keyword arguments `arguments` (bound runner arguments, with path arguments resolved against the run's root), `images` (ordered `EstimateImage` header records), and `device` (MLX device info). An estimator that declares `reference_peak_bytes` also receives the declaration’s measured peak converted to bytes. Return a positive integer estimate of peak MLX allocations in bytes, or `None` outside the supported domain. Use metadata only. |
| `peak_memory_gb` | Measured peak memory in GB; readiness reports fit without blocking runs. |
| `cohort` | The package's `load_model`, for prepared cohorts; see [Reusing a loaded model](#reusing-a-loaded-model). |
| `weights_from` | Map workflow weight arguments to model IDs, such as `{"detector_weights_path": "lung-nodule"}`. Setup prepares each model; resolve omitted paths with `medmlx_core.weights.weights_dir(model_id)`. |
| `superseded_by` | Optional replacement model ID. Recommendations show the replacement without changing the score. |
| `species` | Target species (for example `"human"` or `"mouse"`). Defaults to `"human"` in search ranking. |

Use the runtime's own labels, examples and measurements. Readiness checks runtime
availability; input and checkpoint validation happen during execution.

Invalid declarations and import failures appear in `discovery_errors`.
Duplicate IDs disable both declarations. Unknown fields appear in
`discovery_warnings`; MedMLX 0.4.1 and earlier reject them, so new fields need
a compatible MedMLX version.

## Image combinations

Declare one option per alternative. Each option lists every image required
together, keyed by runner argument. For named channels, use `image_paths.<key>`.
For example, AutoPET takes two images on a shared voxel grid.

```python
MODEL["input_requirements"] = [{
    "images": {
        "image_paths.ct": {"modality": "CT", "units": "HU"},
        "image_paths.pet": {"modality": "PET", "tracer": "FDG", "units": "SUV"},
    },
    "same_grid": True,
}]
```

Every image needs a `modality`. Add `phase`, `sequence`, `contrast`, `tracer`
and `units` only when required. Use separate options for a single arterial
or portal venous CT. Put all four BraTS sequences (`t1`, `t1ce`, `t2`, `flair`)
in one option. Include fixed runner settings in `arguments`, such as
`{"ct": True}` for SynthSeg CT. Callers pass these settings explicitly.
Omit the declaration when the model's image requirements are unknown.

## Reporting outputs

Return `outputs` as a map from role to the path of every file the run wrote, so
callers read `result["outputs"]["mask"]`. Describe a role in `artifacts` with
`medmlx_core.outputs.artifact`; every artifact role must also be an `outputs`
role.

```python
from medmlx_core.outputs import artifact

return {
    "outputs": {"mask": mask_path.as_posix(), "record": record_path.as_posix()},
    "artifacts": {"mask": artifact(
        kind="label_map", coordinate_space="image_voxel",
        labels=[{"value": 1, "name": "spleen"}], grid_of="image_path",
    )},
}
```

Use the standard MedMLX output kinds and coordinate spaces. Name every nonzero label this
call can write. Mask kinds require `labels`. For prompted runs, use the names
from that call's prompts. `grid_of` names the input argument whose grid the
output shares. It and `units` default to `null`. Paths may be absolute or relative
to the run's working directory. A one-shot job preserves invalid output metadata
and reports `outputs_error`. A cohort records the case as failed with
`InvalidOutput`, whether or not the caller requested checkpoints.

## Runtime API

Every runtime exposes the same small API, so code written for one model works
for the next. `describe_model` shows an installed runner's actual signature.

### One `run` per package

Every runtime's entry point is a function named `run`, whatever the task; the
model ID already says what it does. `task` describes the outputs:

| `task` | Usual output roles |
| --- | --- |
| `segmentation` | `mask` |
| `detection` | `detections` |
| `generation` | `image`, `mask` |
| `feature-extraction` | `features` |
| `report-generation` | `report` |
| `correspondence` | forward and reverse warps, certainty fields, sampled matches |

- `run` is exported from the package root (`from unest_mlx import run`) and is
  the function the declaration's `run` names or defaults to; discovery rejects
  any other name.
  Keep the root import free of MLX by exporting lazily.
- `workflow` declarations orchestrate other models and may name any runner.
- A package whose models share one set of arguments has one `run` with a
  required `model` keyword holding the model ID:
  `run(model="radimagenet-resnet50", ...)`. MedMLX passes the declaration's ID
  and hides `model` from callers.
- Models whose inputs or options differ each get a module with its own `run`,
  so `describe` lists exactly their arguments: `nnunet_mlx.named_models.liver.run`.
- Don't add aliases such as `segment()` or `detect()`: `run` is the only one-shot
  entry point.

### Runner argument names

All public arguments are keyword-only and accept `str` or `os.PathLike` paths.
Fixed choices are `Literal` types, so `describe_model` lists them. `root` is
reserved: `medmlx.run`, `start` and `check_run` take it next to the runner's
keywords, so no runner may name a parameter `root`.

| Argument | Meaning |
| --- | --- |
| `image_path` | The case's one input image. Merlin uses `input_path`. |
| `image_paths` | Named models take a map of channel names to registered images, such as `{"ct": "ct.nii.gz", "pet": "suv.nii.gz"}`. The generic `nnunet` runner takes a list in checkpoint channel order. |
| `lesion_mask_path` | Binary lesion mask. |
| `organ_mask_path` | Binary organ mask. |
| `label_map_path` | Integer label map input, such as MAISI labels. |
| `prompt_mask_path` | A mask used as a prompt. nnInteractive uses `initial_mask_path`. |
| `<role>_path` | Other inputs, named by role, such as `video_path`. `mlxradiomics` keeps PyRadiomics' `mask_path` for its ROI mask. |
| `output_dir` | Required. Directory for the output files, created if missing. |
| `weights_path=None` | The model's weights folder, as published. `None` downloads the pinned folder on first use. |
| `overwrite=False` | Replace existing outputs only when true. |
| `precision` | `<arithmetic>-<dtype>`, where the model offers more than one mode. Arithmetic is `source` (the reference implementation's operation order), `fast` (MLX-native kernels in the same dtype) or `compensated` (error-compensated sums); dtype is `fp32`, `tf32`, `fp16`, `bf16` or `fp48`. A runtime with one arithmetic per dtype uses the bare dtype: `fp32`, `tf32`, `fp16`, `bf16`. |
| `scratch_dir=None` | Parent folder for temporary memory-mapped files. |
| `seed` | Integer seed for stochastic models. |
| `prompt` | Text the model reads, such as a question or a target description. |
| `classes` | Names or numeric IDs of the classes to keep in the output. |
| `batch_size` | Slices or frames per forward pass. BiomedParse uses `slice_batch_size` for volume slices and `prompt_batch_size` for decoder prompts. |
| `sw_batch_size` | Sliding windows per network call, under MONAI's name; it changes memory use and speed, not the result. |
| `frame_index` | 0-based slice or frame for 2D prompts. |

Other arguments are model-specific. Check every argument, input and output target
before loading or downloading weights.

`medmlx_core.files` holds the shared checks: `input_file`, `input_channels` for
`image_paths`, `output_targets` for `output_dir` and `overwrite`, and `publish`,
which writes a run's files together and restores earlier ones on failure.
`medmlx_core.weights.model_folder(model_id, weights_path)` returns the caller's
folder or downloads the managed one; record `weights_revision(folder)` in
`details`. Use exactly the registered model ID so `medmlx setup` and runs share a folder.

### Results and errors

Return `outputs` and `artifacts` as described above, plus JSON-only `details`.
Name roles by content, not file format: `mask`, `image`, `probabilities`,
`detections`, `features`, `report`, `metadata`. Masks keep the input grid unless
the model natively produces another; document any shape, affine or orientation change.

Raise `medmlx_core` errors with an actionable message: `InvalidInputError` for bad
inputs, `AssetNotReadyError` for missing or mismatched weights,
`MissingDependencyError` for a missing package and `ModelExecutionError` for
failures during inference. Model-specific errors subclass one of these. `medmlx.run`
and `ModelRun.wait` raise `medmlx.ModelRunError`, whose `category` names the shared
error and whose `hint` carries its setup hint.

### Reusing a loaded model

A package whose model is worth keeping loaded across cases exports
`load_model(*, weights_path=None, ...)`, taking `model` too when it declares
several. It returns an object with a `run` method and `close()`, and
works as a context manager:

```python
from nnunet_mlx.named_models.liver import load_model

with load_model() as model:
    for case in ("a.nii.gz", "b.nii.gz"):
        model.run(image_path=case, output_dir=f"out/{case[:-7]}")
```

Arguments that change the loaded weights or compiled graph belong to `load_model`;
per-case arguments belong to the method. Declare it as `cohort` so
`medmlx.start_cohort` reuses one loaded model per batch of up to 256 cases.
The worker tracks each case by `case_id`. It also passes a supplied ID to the
case method when that method names `case_id` explicitly. A method that accepts
only `**kwargs` receives no tracking ID. The one-shot `run` releases its memory
before returning. Avoid hidden global caches.

### Platform

- Runtimes target macOS arm64 with MLX on Metal. Declare only that environment in
  `pyproject.toml`; there are no backend extras or CPU fallbacks for inference.
- Use `medmlx_core.import_mlx()` and keep source frameworks out of inference.
- Keep declarations and package imports light so discovery can report a model even
  when its runtime is unavailable.

### Warm sessions and stage timings

A provider that declares a cohort loader also supports incremental submissions in Python.
Opening the session calls the loader once. Each submission returns a `CaseResult`.
Leaving the block closes the model, exits its worker and releases the memory reservation.

```python
from medmlx import open_session

with open_session("flexible-unet") as model:
    print(model.load_seconds)
    for frame, destination in incoming_frames:
        case = model.submit(image_path=frame, output_dir=destination)
        if case.ok:
            print(case.outputs["mask"], case.stage_seconds)
        else:
            print(case.error)
```

`load_seconds` measures the loader call. Providers that load individual networks
on first use report that work under `loading` for the case. One-shot
`RunResult` and prepared `CaseResult` objects expose `stage_seconds`. Wrap
provider work in `medmlx_core.timing.measure_stage("loading")`, `"preprocessing"`,
`"inference"` or `"writing"` and finish lazy inference within its measured block.
Only measured stages appear. Repeated work accumulates. Stages on different
threads can overlap. `medmlx_core.weights.weights_dir` and `measure_stage` also
forward download bytes and stage transitions to `medmlx_core.progress` when a
supervised run or TTY CLI consumer is active.

### Testing provider outputs

Run the provider on a small fixture and pass its result to the shared assertion.
List the roles expected for the case. For a mask, supply the original image,
expected label names and the expected `grid_of` input name.

```python
from medmlx_core.testing import MaskFixture, assert_provider_outputs

assert_provider_outputs(result, roles={"mask"}, masks={
    "mask": MaskFixture(frame_path, {0: "background", 255: "tools"}, "image_path"),
})
```

The assertion opens each mask, checks its values and compares its pixel dimensions
or NIfTI dimensions and voxel-to-world affine with the reference. Providers with
non-image outputs can pass just the expected roles to check the files.

## Models declared by runtimes

Each runtime registers its own models. `nnunet-mlx` declares `nnunet-pancreas`,
`nnunet-brats2021`, `mrsegmentator`, `nnunet-liver` and `nnunet-autopet`;
`totalsegmentator-mlx` declares `totalsegmentator`; `fdg-pet-ct-mlx` declares
`fdg-pet-ct`. Their READMEs document weights, inputs and options. `medmlx describe
<model>` shows the arguments of any installed model.

## Checkpoint discovery

`medmlx.list_checkpoints` (CLI: `medmlx checkpoints`) lists source references and
channel order. `runner_installed` reports whether a runner was discovered;
`qualification=not_assessed_by_catalog` is the catalog's status.

Liver (Zenodo 18807203) and AutoPET II (Zenodo 8362371) correspond to
`nnunet-liver` and `nnunet-autopet`. AutoPET takes `image_paths={"ct": ..., "pet": ...}`.
Use `setup` to download supported assets.

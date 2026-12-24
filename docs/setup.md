# Automatic weights and readiness

## Model weights

This page describes the published release. See the
[PyPI documentation](https://pypi.org/project/medmlx/) for the published package
and the [release notes](release-notes.md) for source-only features.

Install the [CLI and MCP server](../README.md#install) or add MedMLX to a
[Python project](../README.md#python). You can choose a smaller
[model group](models.md#package-options). MedGemma requires a separate
[`med-vlm-mlx` installation](medvlm-bridge.md).

Most models download their weights on first use to
`~/.cache/medmlx/<model_id>`. To use a local copy, pass its folder as
`weights_path`. Multi-model workflows may need a separate path per model.

Automatic assets are not currently configured for `medgemma`, `medgemma-2` or
`mrsegmentator`; those runners require a compatible local `weights_path` folder.

Downloads resume after interruptions and are cached for offline use. Concurrent
requests share the download. Set `MEDMLX_ASSET_CACHE` to move the cache.
Run details record the downloaded Hub commit as `weights_revision`; for local
folders, it is `null` unless known. Explicit paths are used as supplied.

Variants are model IDs, including `nnunet-liver`, `nnunet-autopet`,
`segresnet-renal-cect`, `mlx-generate-ctmr-ct`, `mlx-generate-ctmr-mr` and
`mlx-generate-ctmr-mr-brain`. No separate setup IDs or bundle arguments are needed.
Weight-free models, such as radiomics and FDG PET synthesis, do not download
weights; their actual image, mask and profile inputs remain explicit.

## Check an installation

Run `medmlx doctor` to check Python, MLX and
Metal, available memory, installed model runtimes and cached weights.
Add a model ID to check just that model or an optional workflow.

```sh
medmlx doctor
medmlx doctor mlx-segment-ct
medmlx doctor mlx-segment-ct --format json
```

The report leaves out paths, model IDs, device names, logs and raw errors.
It reports missing downloads and manual weights separately from installation
failures. Exit code 1 means a check failed. Warnings alone return 0.

Doctor runs no inference and downloads no weights. Use `medmlx check` with
your actual arguments to check inputs and `medmlx setup MODEL_ID` to cache
an automatic download before going offline.

## Optional offline pre-download

```sh
medmlx setup --all --progress
medmlx setup mlx-segment-ct --progress
```

The first command pre-downloads installed models. The second pre-downloads one.
Normal runs use the same helper. Models that require manual asset setup are
reported as unsupported; `--all` records them as failures. It continues after
individual failures and exits nonzero for partial completion or discovery errors.
Successful caches remain usable on retry. Setup downloads weights without running the model.
To update or repair a cached model, run `medmlx setup MODEL_ID --refresh`.
Use `--all --refresh` to refresh every installed model. Explicit local folders
are never modified by these commands.

`medmlx setup --all --plan` describes the operation without downloading. With no
arguments, `medmlx setup` lists installed models and their source repositories.
The same calls are available in Python as `setup_all()`, `setup_model(model_id)`,
`list_setup_plans()` and `setup_plan(model_id)`.

## Describe, readiness, check and checkpoints

`describe` shows the runner's arguments, units, ranges and instructions.
Relative paths resolve against `--root`.

`readiness [MODEL_ID ...]` reports `runtime_ready` for imports, provider checks
and Metal; it does not validate run inputs or weights. `check MODEL_ID
KEY=VALUE ...` checks one run: argument names, required arguments, that local
input and weight paths exist, that weights are supplied or cached, and that NIfTI
inputs have readable headers, without running inference or creating outputs. Its
`run_ready` is `true` when all of these pass, `false` for a known blocker, and
`null` when something could not be checked, such as a non-NIfTI input or weights
the run would download first. `true` does not prove that the weights and images
are compatible. Python has the same checks as `model_readiness(model_ids)` and
`check_run(model_id, **arguments)`.

On an M5 Max, check memory for a liver CT at a specific cubic patch size with
`medmlx check nnunet-liver image_path=ct.nii.gz output_dir=liver patch_size=96 precision=fast-fp32`.
Under `memory`, `effective_peak_memory_gb` with `peak_memory_source="input_estimate"` predicts
peak MLX allocations from the CT header and inference settings. `fits` compares that estimate
with current available memory. CPU preprocessing and other processes consume additional memory.
Providers and settings without an estimate use the existing declared or measured peak.

`checkpoints` lists known source references for the named nnU-Net models,
including liver and AutoPET. It does not download assets or validate a checkpoint.
The same action is available as `list_checkpoints` in Python and MCP.

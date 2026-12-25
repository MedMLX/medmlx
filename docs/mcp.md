# MedMLX MCP server

Run medical imaging models on Apple Silicon from an MCP client. The client
starts `medmlx serve` and communicates over standard input/output (stdio).

This is the inference server in the `medmlx` Python package. See the
[release notes](release-notes.md) for what changed in each version.

## Install and connect

You need macOS on Apple Silicon, Python 3.13 or 3.14, Metal, and
[uv](https://docs.astral.sh/uv/getting-started/installation/). If uv is missing,
install it with `brew install uv`. [Install MedMLX with MCP](../README.md#install)
or run it directly on demand with `uvx`:

```sh
mkdir -p "$HOME/medmlx-work"
uvx --python 3.13 --from "medmlx[all,mcp]" medmlx serve --root "$HOME/medmlx-work"
```

The first `uvx` start downloads every runtime, which can take longer than a
client's startup timeout.

For a smaller install, choose a [model group](models.md#package-options) and keep `mcp`.

Find the executable and check its environment before connecting a client.

```sh
MEDMLX="$(uv tool dir --bin)/medmlx"
printf '%s\n' "$MEDMLX"
"$MEDMLX" models
"$MEDMLX" runtime
```

`models` lists discovered declarations and reports `discovery_errors` and
`discovery_warnings`; `runtime` reports MLX and Metal availability. Discovery alone does not mean
weights are staged or a particular input is valid.

Runners with automatic assets download their configured Hub files when
`weights_path` is omitted. Optionally run `medmlx setup --all` before working
offline, or pass your own local folder as `weights_path`. The setup command
reports models and workflows that need manual assets. Readiness never downloads
weights. [MedGemma](medvlm-bridge.md) requires local weights.

Choose a working directory for inputs and results. The examples below create
`~/medmlx-work`; replace it with your own folder. `--root` sets the workers'
working directory, so relative input and output paths resolve there. It must
already exist. If omitted, the server uses its startup working directory, which
may differ from the directory where you interact with the client. Add
`--restrict-root` to reject path arguments that resolve outside that directory.

### Claude Desktop

Build the `.mcpb` desktop extension in a [source checkout](#source-checkout-development)
with `uv run python scripts/build_mcpb.py`, which also needs Node.js for `npx`.
Open `dist/medmlx.mcpb` in Claude Desktop and choose a work folder, which
becomes the server root. Claude Desktop provisions Python and dependencies automatically.

### Claude Code

Register the server in your user configuration, using the absolute executable
path from `uv tool dir --bin`:

```sh
mkdir -p "$HOME/medmlx-work"
claude mcp add --scope user medmlx -- "$(uv tool dir --bin)/medmlx" serve --root "$HOME/medmlx-work"
claude mcp list
```

Or install it as a Claude Code plugin, which also adds the bundled `skills/medmlx` Agent Skill:

```text
/plugin marketplace add MedMLX/medmlx
/plugin install medmlx@medmlx-tools
```

### Codex

The absolute executable path ensures that Codex starts the installed tool
environment:

```sh
mkdir -p "$HOME/medmlx-work"
codex mcp add medmlx -- "$(uv tool dir --bin)/medmlx" serve --root "$HOME/medmlx-work"
codex mcp list
```

Use `/mcp` in the Codex terminal UI to check its MCP server list. See
the [Codex MCP documentation](https://developers.openai.com/codex/mcp/) for
client configuration and troubleshooting.

### Cursor

Add it in `~/.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "medmlx": {
      "command": "uvx",
      "args": ["--python", "3.13", "--from", "medmlx[all,mcp]", "medmlx", "serve", "--root", "/absolute/path/to/medmlx-work"]
    }
  }
}
```

### VS Code

Add it in `.vscode/mcp.json`:

```json
{
  "servers": {
    "medmlx": {
      "type": "stdio",
      "command": "uvx",
      "args": ["--python", "3.13", "--from", "medmlx[all,mcp]", "medmlx", "serve", "--root", "/absolute/path/to/medmlx-work"]
    }
  }
}
```

### Persistent HTTP server (port 8766)

Run one loopback streamable HTTP server so long inference jobs survive client
disconnects and multiple agent sessions share one server:

```sh
medmlx serve --http --root "$HOME/medmlx-work"
```

It binds strictly to `http://127.0.0.1:8766/mcp` (override with `--port`) and
rejects non-localhost `Host`/`Origin` headers. Requests require a bearer token
stored with mode `0600` at `~/.config/medmlx/mcp-http-token` (or
`$XDG_CONFIG_HOME/medmlx/mcp-http-token`); `medmlx serve --http` creates the
file on first start and reuses it across restarts. Add `--restrict-root` to
reject paths outside the root. Connect Claude Code after starting the server
once so the token file exists:

```sh
claude mcp add --scope user --transport http medmlx http://127.0.0.1:8766/mcp --header "Authorization: Bearer $(cat ~/.config/medmlx/mcp-http-token)"
```

Other HTTP MCP clients must send the same `Authorization: Bearer <token>`
header with the contents of that file.

### JSON-configured clients

For clients that use `mcpServers`, add this entry to the client's configuration.
Replace both placeholders with absolute paths: the installed executable shown
above and an existing working folder. JSON configuration does not expand shell
variables or `~`.

```json
{
  "mcpServers": {
    "medmlx": {
      "command": "/absolute/path/to/medmlx",
      "args": ["serve", "--root", "/absolute/path/to/medmlx-work"]
    }
  }
}
```

Restart your client or start a new session after registration, then ask it to
list the installed MedMLX models and report `runtime_info`. Registration is a
client setting; installing MedMLX does not register it automatically.

## Source checkout (development)

For development and unreleased changes, install from a source checkout. This
example installs MCP and the segmentation family; use `generate`, `vision`,
`vlm` or `all` in place of `segment` for other families:

```sh
git clone https://github.com/MedMLX/medmlx.git
cd medmlx
uv sync --locked --no-dev --extra segment --extra mcp
.venv/bin/medmlx models
.venv/bin/medmlx runtime
```

Use the checkout's absolute `.venv/bin/medmlx` path in the client configurations
above. For example, run this from the checkout to register it with Codex:

```sh
mkdir -p "$HOME/medmlx-work"
codex mcp add medmlx -- "$PWD/.venv/bin/medmlx" serve --root "$HOME/medmlx-work"
```

Keep the checkout and its environment at that path so the client can start it.

## Match available scans

Use `list_models` with `modality` to discover models that use a scan type. CT
alone finds AutoPET even though it also needs PET. To check a study against the
declared inputs, pass `available_inputs` with one object per scan.

```json
{
  "query": "autopet",
  "available_inputs": [
    {"modality": "CT", "units": "HU"},
    {"modality": "PET", "tracer": "FDG", "units": "SUV"}
  ]
}
```

Each returned `input_requirements` entry is a complete alternative. Each image
in that entry needs a distinct scan with every declared attribute. Extra scans
are fine. Use the values in `describe_model`, including phase and sequence
names. Matching ignores case. Models without declarations appear only when
all input filters are omitted.

For AutoPET, `image_paths.ct` and `image_paths.pet` become
`"image_paths": {"ct": "ct.nii.gz", "pet": "pet.nii.gz"}` in the run arguments.
Include any `arguments` from the chosen option. `same_grid: true` means the
images must share a voxel grid. `check_run` checks the channel names and
compares the converted NIfTI grids for those channels.

When you include a `query` or `output_label` with `available_inputs` or
`dicom_dir`, check `unmatched_inputs` for models that lack a complete set
of scans. Each `missing` entry lists the channels needed for one alternative.
An empty entry with a distinct-series warning means one scan would have
to fill more than one channel.

### Match a DICOM folder

Pass `dicom_dir` to `list_models` in place of `available_inputs`. For example,
this request looks for the four MRI sequences that BraTS requires.

```json
{"dicom_dir":"scans","query":"brats"}
```

MedMLX reads the folder and nested subfolders, recording each series's `folder`,
grouping series by study, and comparing slice headers. Discovery creates no files.

1. Inspect `dicom_series` even when no model matches. Each row gives the original
   modality, normalized `image_input`, `review` notes and a proposed `suggested_path`.
   An excluded series has a null `image_input`.
2. Each model's `dicom_matches` lists candidate series UIDs by runner argument.
   `option_index` selects a zero-based entry in that model's returned
   `input_requirements`. If several candidates fit a channel, `input_arguments`
   is null. Choose distinct series from the same study before proceeding.
3. Verify the anatomy, acquisition and alignment. Call `convert_dicom` for each
   selected UID with its `suggested_path` as `output_path`. Use the proposed
   `input_arguments` with the remaining runner arguments, such as `output_dir`,
   in `check_run`. Adjust paths if you chose different destinations.

Automatic matching covers classic single-frame CT, MR and PET series. It skips
localizers, derived images and multiframe objects. Phase and sequence names
can come from the series description. Conflicts require review. A contrast
agent name alone does not establish timing. Missing attributes cannot satisfy
requirements for those attributes.

The matcher uses the DICOM definitions for [CT units](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.8.2.html),
[contrast phases](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.16.2.html),
[MR acquisition contrast](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.8.13.3.html),
[FDG](https://dicom.nema.org/medical/dicom/current/output/chtml/part16/sect_CID_3107.html)
and [PET units](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.8.9.html).
It recognizes FDG from the radiopharmaceutical name or code. PET activity
concentration (`BQML`) needs a separate conversion to satisfy an SUV requirement.

## Run a model

The client may expose these tools directly or let an agent call them on your
behalf. A typical sequence is:

1. Call `runtime_info` and `list_models` to inspect the host and available IDs.
   For a liver CT cohort, pass `{"task":"segmentation","modality":"CT","output_label":"liver","cohort":true}`
   to `list_models`. Inspect `matched_labels` for each model's label values.
2. Call `describe_model` for the selected ID. Its `parameters` come from the
   runner signature, and `instructions` reproduce the provider's docstring.
   Follow the provider's requirements for inputs, weights, units, and output.
3. Call `check_run` with the model ID and the intended arguments. Fix any
   known blockers before starting a run. If its `weights.source` is
   `download`, call `setup_model` and wait for that job with `get_job`.
4. Call `run_model`, retain its `job_id`, and call `get_job` until the state is
   terminal. Inspect the result or error and the provider's output files.
5. Call `summarize_output` and `preview_output` on output masks with that `job_id`
   to report named label volumes and show a slice, or `export_dicom_seg` to write a
   DICOM Segmentation (`.dcm`) aligned to the source DICOM series.

A DICOM folder is converted first with `convert_dicom` (see Inputs and outputs).

For a runnable example that creates synthetic inputs and exercises the actual
MCP session without model weights, see the [FDG smoke walkthrough](mcp-smoke.md).

For example, after staging a compatible converted TotalSegmentator model and a
CT NIfTI image, a client can call the following tools with these JSON arguments.
The paths are examples relative to the server root; replace them with your own.
The [TotalSegmentator provider](https://github.com/MedMLX/totalsegmentator-mlx)
documents its model folders, modes, and input requirements.

`describe_model`:

```json
{"model_id": "totalsegmentator"}
```

`check_run`:

```json
{
  "model_id": "totalsegmentator",
  "arguments": {
    "weights_path": "models/total",
    "image_path": "inputs/ct.nii.gz",
    "output_dir": "results/ct-total"
  }
}
```

If appropriate for the task, pass the same request to `run_model`:

```json
{
  "model_id": "totalsegmentator",
  "arguments": {
    "weights_path": "models/total",
    "image_path": "inputs/ct.nii.gz",
    "output_dir": "results/ct-total"
  }
}
```

Use the returned `job_id` with `get_job`. For example, replacing the placeholder
ID with the returned value:

```json
{"job_id": "RETURNED_JOB_ID", "wait_seconds": 30}
```

Repeat while the state is `running`. A job can also finish before the first
poll. TotalSegmentator writes `mask.nii.gz` to the selected output directory;
its default is to refuse to replace an existing mask. The server's job result
contains the provider's output paths and details when the run succeeds.

## Inputs and outputs

`run_model`, `run_cohort`, `check_run`, and sessions accept a DICOM series folder directly as any
image input (`image_path`, `input_path`, `image_paths`, `moving_path`, `fixed_path`). When a folder
holds several series, include `series_uid` in `arguments` (or per case in `run_cohort`). When a run
from DICOM produces a non-empty 3D NIfTI mask, MedMLX writes `seg.dcm` beside the mask and adds it
to `outputs["dicom_seg"]` and `artifacts["dicom_seg"]`.

For manual inspection or standalone conversion, `list_dicom_series` shows the series in a
folder (pass `recursive: true` for nested exports to include each series's `folder`), and
`convert_dicom` writes one image series as NIfTI with its geometry and
rescaled values (Hounsfield units for CT). Non-image objects such as SEG, RTSTRUCT
and SR are refused. Each slice in a stack needs a patient position within 0.001 mm of its output grid point.
DICOM conversion uses SimpleITK and pydicom, and DICOM SEG export adds highdicom;
all three install with `medmlx[all]` or `medmlx[dicom]`.

After a segmentation run, `export_dicom_seg` writes a 3D NIfTI mask as a bit-packed
`BINARY` DICOM Segmentation (`.dcm`) file referencing the source DICOM series. It
verifies exact voxel-to-world alignment without resampling (permuting or flipping axes
losslessly when needed), maps label names from `job_id` or `model_id` to SNOMED CT
category, type and laterality codes, and refuses to replace an existing file.

For multiframe NIfTIs, `frame` selects the zero-based frame to measure or preview.
The summary includes the full canonical shape and the selected frame.
After a run, `summarize_output` reports intensity ranges for NIfTI images, voxel
counts and volumes in mL for NIfTI masks, and pixel counts for PNG masks. Pass
`job_id` to use the matching artifact's type and label names. Paths resolve
against the server root. For a file with no matching artifact, `model_id` supplies
the model's declared names. `names_from` records `"outputs"`, `"declaration"` or `null`.

`preview_output` accepts the same `job_id` and `model_id`. It returns a PNG and
the same structured summary, including `labels` and `names_from`. Named labels
appear in a legend. The PNG also stores `labels` as JSON and `names_from` as text
(`outputs`, `declaration` or `null`). In Python, `result.summarize(role)` and
`result.preview(role)` name labels from a run's own outputs, and
`medmlx.preview_output` returns PNG bytes.

Previews show the slice with the most labeled voxels in radiological orientation
(patient right on the image left). Pass `image_path` to overlay the mask on its
scan. PNG masks retain source pixel orientation and accept a same-size PNG or JPEG background.

## Memory

By default, one model runs at a time across all MedMLX sessions on the Mac.
A second run returns `busy`; use `memory_status` to see the active run.
`MEDMLX_MAX_RUNS` raises this limit. Downloads can run alongside inference.

Readiness reports `fits: false` when the expected peak exceeds available
memory, but still allows the run. The estimate uses the larger of the model's
declared peak and the highest measured peak for its installed package version.
Measurements cover MLX allocations in decimal GB; allow additional memory for
preprocessing, macOS and other applications.

Each successful worker reports `measured_peak_memory_gb`. Peaks are saved in
`~/.cache/medmlx/peaks.json` (`MEDMLX_PEAKS` overrides the path).
`describe_model`, `model_readiness`, `check_run` and `memory_status` expose the
declared, measured and effective peaks, plus `peak_memory_source`.

## Readiness and jobs

`model_readiness` checks installed models, all of them when `model_ids` is
omitted. Its `runtime_ready` means the provider/import checks and the Metal check
passed; it does not validate a run. `check_run` checks one run of one model.
Its `run_ready` is `false` for a known blocker. It is `true` when every check
passed: the runtime and Metal, argument binding, input and weight paths, weights
supplied as `weights_path` or already cached, and a readable NIfTI header for
every input file. Otherwise it is `null`: no blocker was found, but something
could not be checked, such as a non-NIfTI input or weights the run would download
first. `weights` reports where the weights come from (`argument`, `cache`,
`download` or `manual`), and `image_checks` lists each NIfTI input's shape. No
check runs the model or proves that weights and images are compatible.

`run_model` checks the
signature and Metal before starting a worker; the provider then validates image
contents, geometry, checkpoint compatibility and output paths during execution.

Tool errors carry a code and a next step, for example
`invalid_arguments: ...` followed by `Next: Call describe_model for the runner's
parameter names.` The codes are `unknown_model`, `unknown_job`,
`unknown_session`, `invalid_arguments`, `manual_setup`, `busy`, `output_busy`,
`metal_unavailable`, `missing_dependency`, `path_outside_root`,
`filesystem_error` and `runtime_error`.

Jobs have states `running`, `completed`, `failed`, or `cancelled`. `get_job`
accepts `wait_seconds` from 0 to 60; its default is 30 (pass `0` for an instant
poll). It returns a log tail and, once available, a result or error. `list_jobs`
lists the server's jobs, and `cancel_job` stops a running worker and its child
processes. In stdio mode, each client starts its own server, and disconnecting
cancels active workers and removes temporary control files. A
`medmlx serve --http` server keeps jobs across reconnects and shares them with
every connected client.

A successful result with invalid `outputs` or `artifacts` carries
`outputs_error` on the job. Its result stays unchanged and its state remains
`completed`. Output tools then ignore the run's labels and use an explicit
`model_id` for names when given.

A failed job's `error` has the exception's `type` and `message`. It adds
`category` when the provider raised a shared MedMLX error (`InvalidInputError`,
`AssetNotReadyError`, `MissingDependencyError` or `ModelExecutionError`) and
`hint` when that error carries a setup hint.

## Tool reference

| Tool | Arguments | Purpose |
| --- | --- | --- |
| `runtime_info` | None | Report server root, platform, package versions, and MLX/Metal status. |
| `list_packages` | None | Show model families, runtime packages, installed versions, and discovery errors. |
| `list_models` | Optional `task`, `family`, `query`, `output_label`, `cohort`, `modality`, `available_inputs`, `dicom_dir`, `fits_memory`, `cached`, `trainable`, `limit`, `offset`, `verbose` | Search metadata and labels with `query`. Require a full label name with `output_label`. [Filter by available scans](#match-available-scans) or [match a DICOM folder](#match-a-dicom-folder). |
| `recommend_models` | `goal`, optional `modality`, `available_inputs`, `dicom_dir`, `task`, `fits_memory`, `cached_only`, `limit` | Rank installed models by goal, available scans and resource requirements. Supply either `available_inputs` or `dicom_dir`. |
| `list_checkpoints` | Optional `model_id` | List checkpoint sources and channel order without downloading weights. |
| `describe_model` | `model_id` | Show the runner's parameters, instructions, all declared `input_requirements`, `labels`, `example_arguments` and peak memory. |
| `model_readiness` | Optional `model_ids`, `limit`, `offset`, `only_unready`, `full` | Check that models are installed and Metal works; returns a compact summary plus a paginated page when `model_ids` is omitted. |
| `check_run` | `model_id`, `arguments` | Check one run's argument binding, input and weight paths, weights and NIfTI headers without running it. |
| `setup_model` | `model_id` | Download a model's pinned weights as a job; the result gives the `weights_path` folder. |
| `run_model` | `model_id`, `arguments` | Start a supervised worker and return its job record. |
| `run_cohort` | `model_id`, `cases`, optional `preparation`, `batch_size`, `checkpoint_dir`, `resume`, `retry_failed`, `csv_path` | Run ordered batches of 1 to 256 cases per model load and return the job record. |
| `open_session` | `model_id`, optional `preparation`, `idle_timeout_seconds` | Load a model for repeated calls and return a session ID. The idle timeout defaults to 300 seconds. |
| `session_step` | `session_id`, optional `method`, `arguments` | Call a method on the loaded model. The default method is `run`. |
| `close_session` | `session_id` | Unload the model and free its GPU memory. |
| `get_job` | `job_id`, optional `wait_seconds` | Get a job's state, log tail, and eventual result or error. |
| `list_jobs` | None | List the server's jobs. |
| `cancel_job` | `job_id` | Stop a running job and its child processes. |
| `memory_status` | None | Report total and available memory and every MedMLX model run holding memory on this Mac, including the declared, measured and effective peaks used at admission. |
| `list_dicom_series` | `directory`, optional `recursive` | List series with modality, description, file count, acquisition metadata and review notes; set `recursive` for nested exports and each series's `folder`. |
| `convert_dicom` | `directory`, `output_path`, optional `series_uid` | Convert one DICOM image series to a new NIfTI file. |
| `export_dicom_seg` | `mask_path`, `dicom_dir`, `output_path`, optional `series_uid`, `model_id`, `job_id`, `series_description`, `algorithm_type` | Export a 3D NIfTI mask as a new bit-packed `BINARY` DICOM SEG (`.dcm`) file. |
| `discover_cohort` | `model_id`, `directory` | Check nested DICOM studies for missing scans, ambiguous series and grid mismatches. |
| `prepare_cohort` | `model_id`, `directory`, `output_dir` | Convert eligible studies and write [run arguments](#prepare-a-dicom-cohort) in a new directory. |
| `qc_cohort` | `cases`, `output_dir`, optional `job_id`, `role`, `channel`, `rules`, `allow_empty` | [Review 3D segmentations](#review-segmentation-masks) and export measurements and flagged overlays. |
| `summarize_output` | `path`, optional `model_id`, `job_id`, `frame`, `image_path` | Report geometry, intensities or label volumes for NIfTI files and pixel counts for PNG masks. |
| `preview_output` | `path`, optional `image_path`, `model_id`, `job_id`, `frame`, `axis`, `slice_index`, `montage`, `window`, `focus_label`, `grid_overlay` | Return a PNG and the output summary. Select a slice, a montage or a label to inspect. |

If models are missing, check the installed family and `discovery_errors`. If a
run is blocked, inspect `runtime_info`, the `check_run` reason and setup hint, and
the job's error and log tail. `list_checkpoints` is a source catalog, not a list
of installed or validated model weights.

The server also exposes MCP resources (`medmlx://models`, `medmlx://models/{model_id}`,
`medmlx://jobs/{job_id}`) and workflow prompts (`segment-ct`, `measure-organ`,
`prepare-cohort`, `review-mask`, `register-scans`, `radiomics-workflow`).

## Prepare a DICOM cohort

Call `discover_cohort` with a model that declares `input_requirements`.
The same arguments work in Python and MCP.

```json
{"model_id":"nnunet-brats2021","directory":"studies"}
```

MedMLX reads headers recursively and groups series by Study Instance UID.
Two visits by the same patient stay separate. The series for one study can
occupy different folders. Keep each series in one folder. The scan rejects
nested symbolic links.

Check `issues` for folders or series that could not be inspected. Review
`counts` and use `studies` to match each `case_id` to its study and series UIDs.

| Status | Meaning |
| --- | --- |
| `ready` | One set of series supplies the required inputs and passes the header checks. |
| `missing` | `missing` lists the sequences, phases or other attributes needed for each alternative. |
| `review` | Check `candidates` and `reasons` for ambiguity, inconsistent geometry or additional runner arguments. |

For example, a BraTS study with T1, postcontrast T1 and T2 still needs
`image_paths.flair`. Two FLAIR series require a choice. MedMLX leaves both
studies out of the case list.

Each selected volume needs at least two consistently positioned slices.
When `same_grid` is true, MedMLX compares dimensions, spacing, orientation,
position and available frame-of-reference UIDs using the
[DICOM image plane attributes](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.2.html).
It compares the converted NIfTI grids in millimeters using the
[coded sform or qform](https://nipy.org/nibabel/nifti_images.html).
Matching grids alone cannot establish anatomical alignment. Verify coverage
and registration before inference.

Call `prepare_cohort` with the same inputs and a new output directory.

```json
{"model_id":"nnunet-brats2021","directory":"studies","output_dir":"prepared"}
```

Preparation repeats discovery and rechecks the selected headers before
conversion. Only `prepared` cases enter the manifest. Inspect `reasons` for
any `failed` conversions. If no case succeeds, `manifest_path` is null.
Preparation neither downloads weights nor runs a model.

* With `execution` set to `run_cohort`, pass `model_id` and `cases` to
  `run_cohort`. The CLI accepts the same list with
  `medmlx cohort nnunet-brats2021 --cases prepared/cases.json`.
* With `execution` set to `run_model`, each entry in `runs.json` contains
  `model_id` and `arguments` for one `check_run` and `run_model` request.
  Renal SegResNet and UNesT use this format.

## Cohort jobs

Pass the full case list to `run_cohort`. Each case can include a unique string
`case_id`. Use separate output paths for each case. The default batch size is 256.
Poll `get_job` for `progress`, which reports counts, percent, batch number and
`eta_seconds`. The estimate starts after the first new case finishes.

Set `checkpoint_dir` to save outcomes and `csv_path` for a final table of
successes, failures and model results. After an interruption, send the same
request with `resume` set to `true`. To include failed cases, fix their
inputs in place and set `retry_failed` to `true`. Check `result.failed` even
when the job completed.

With `--restrict-root`, the server copies each finished case's outputs, and the
checkpoint folder when set, back to the root when it finalizes the job,
including after cancellation or a worker crash.

## Review segmentation masks

Pass `qc_cohort` the completed `job_id` and the original `cases` from
`run_cohort`. Keep the order and case IDs. The tool reads mask paths and
label names from the job. Use `role` for an output other than `mask` and
`channel` to select the source scan for `image_paths`, such as `flair`.
In Python, use `medmlx.qc_cohort(cases, "review", job=result.job)`.

For existing masks, supply the source and mask paths directly. Compare
cases with the same acquisition protocol and label definitions.

```json
{
  "cases": [
    {"case_id":"A","image_path":"A/ct.nii.gz","mask_path":"A/mask.nii.gz"},
    {"case_id":"B","image_path":"B/ct.nii.gz","mask_path":"B/mask.nii.gz"}
  ],
  "output_dir":"review",
  "rules":[{"value":1,"required":true},{"value":2,"min_largest_fraction":0}]
}
```

Read `counts` and `flagged` first. The CLI exits with code 1 if a case
failed. Cases marked `review` alone leave the exit code at 0.

| Status | Meaning |
| --- | --- |
| `failed` | A case failed inference, has unreadable or incompatible inputs, has invalid labels, lacks a required label or failed to produce a preview. Empty masks fail unless `allow_empty` is true. |
| `review` | At least one label touches an image face, is fragmented, falls outside a specified volume range or is a cohort outlier. |
| `pass` | The configured checks found no issues. Anatomical accuracy still requires a separate assessment. |

Use `required` for structures that must be present even when empty masks
are allowed. By default, a label triggers review if its largest
[26-connected component](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.label.html)
contains less than 99% of its voxels. Set `min_largest_fraction` between
0 and 1 per label. The example disables this check for label 2, which
can represent multiple separate regions.

Set `min_ml` and `max_ml` per label when the study defines volume limits.
MedMLX also compares each label with its cohort once at least eight
nonfailed cases contain that label. It uses inclusive quartiles and
[Tukey's inner fences](https://www.itl.nist.gov/div898/handbook/prc/section1/prc16.htm),
1.5 interquartile ranges below Q1 and above Q3. The report records the
limits in `fences_ml`. Missing labels contribute no volume to the distribution.

The source and mask must be 3D NIfTI files with matching dimensions and
[coded transforms](https://nipy.org/nibabel/nifti_images.html) within
0.00001 mm per affine entry. MedMLX assumes millimeters for unspecified units.
It never resamples a mask. A grid mismatch prevents measurement and overlay.

* `qc.csv` has one row per foreground label and retains cases without a
  measurement. `bbox_ijk` uses zero-based, half-open intervals in the stored
  voxel axes. `i-` and `i+` denote the first and last planes of the first axis.
* `qc.json` adds scan and mask geometry, source paths, rules, measurements
  and failure reasons.
* Each renderable flagged case gets one PNG. It shows the source and the
  first flagged label, with a box marking any magnified detail. A boundary
  flag selects an edge slice. `axial_index` is zero-based in canonical
  orientation. Empty masks show the middle source slice.

## Files and permissions

`--root` sets the working directory for relative paths. Add `--restrict-root`
to reject input and output paths outside it; managed weight caches remain
accessible. Runners use the operating system's permissions and may download
assets. Results and logs are returned to the MCP client.

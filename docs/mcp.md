# MedMLX MCP server

Run medical imaging models on Apple Silicon from an MCP client. The client
starts `medmlx serve` and communicates over standard input/output (stdio).

This is the inference server in the `medmlx` Python package. See the
[release notes](release-notes.md) for what changed in each version.
This page describes the development server. Release 0.17.0 has 28 tools. There,
use `memory_status` and `list_packages` where this page says `runtime_info`
reports memory or packages; `runtime_info` takes no arguments and
`list_checkpoints` is also a tool. Check the tool list in your connected client
before reusing a saved prompt. Other unreleased behavior is marked below.

## Install and connect

You need macOS on Apple Silicon, Python 3.13 or 3.14, Metal, and
[uv](https://docs.astral.sh/uv/getting-started/installation/). If uv is missing,
install it with `brew install uv`. [Install MedMLX with MCP](../README.md#install)
for a persistent executable, or start a temporary server with `uvx`:

```sh
mkdir -p "$HOME/medmlx-work"
uvx --python 3.13 --from "medmlx[all,mcp]" medmlx serve --root "$HOME/medmlx-work"
```

The first `uvx` start downloads every runtime, which can take longer than a
client's startup timeout.

For a smaller install, choose a [model group](models.md#package-options) and keep `mcp`.

After `uv tool install`, find the executable and check its environment before
connecting a client. If you only used `uvx`, skip this check and configure
your client with the [on-demand command](#cursor).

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

Download [medmlx.mcpb](https://github.com/MedMLX/medmlx/releases/latest/download/medmlx.mcpb)
and open it in Claude Desktop. Choose a folder for your scans and results.
Claude Desktop installs Python and MedMLX for you.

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

Automatic matching covers classic single-frame CT, MR and PET series.
It excludes localizers, reformats and multiframe objects. The development
version rejects MONOCHROME1 for these modalities because the reader inverts the
stored values for display. Use a MONOCHROME2 export.

Phase and sequence names can come from the series description. A contrast
agent name alone does not establish timing. If the description is ambiguous,
review the scan and select the series directly. The model must be able to
run with the confirmed attributes alone.

The matcher uses the DICOM definitions for [CT units](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.8.2.html),
[contrast phases](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.16.2.html),
[MR acquisition contrast](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.8.13.3.html),
[FDG](https://dicom.nema.org/medical/dicom/current/output/chtml/part16/sect_CID_3107.html)
and [PET units](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.8.9.html).
It recognizes FDG from the radiopharmaceutical name or code. PET stored as activity
concentration (`BQML`) counts as SUV when its headers allow the conversion that
`convert_dicom` applies. Otherwise `review` names the header that is missing.

## Run a model

The client may expose these tools directly or let an agent call them on your
behalf. A typical sequence is:

1. Call `runtime_info` and `list_models` to inspect the host and available IDs.
   For a liver CT cohort, pass `{"task":"segmentation","modality":"CT","output_label":"liver","cohort":true}`
   to `list_models`. Inspect `matched_labels` for each model's label values.
2. Call `describe_model` for the selected ID. Its `parameters` come from the
   runner signature, and `instructions` reproduce the provider's docstring.
   Follow the provider's requirements for inputs, weights, units, and output.
3. Call `check_run` with the model ID and arguments. For the
   [sample CT](https://raw.githubusercontent.com/wasserth/TotalSegmentator/d89e47f73d24f5fba732a715aeb6fdc0ae34526b/tests/reference_files/example_ct_sm.nii.gz), use `mode=fast` with
   `totalsegmentator` or with `measure` and `preset=liver`. If the only pending
   check is the 66 MB fast weight download (`run_ready` is `null` and
   `weights.source` is `download`), go straight to step 4. For other downloads,
   call `setup_model`, wait for that job with `get_job` and repeat `check_run`
   after setup succeeds. Resolve any other issues before running.
4. Call `run_model`, retain its `job_id`, and call `get_job` until the state is
   terminal. Inspect the result or error and the provider's output files.
5. Call `summarize_output` and `preview_output` on output masks with that `job_id`
   to report named label volumes and show a slice, or `export_dicom_seg` to write a
   DICOM Segmentation (`.dcm`) aligned to the source DICOM series.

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
and SR are refused.

PET in Bq/mL becomes body-weight SUV, calculated from the injected dose, injection
time, half-life and patient weight in the headers. The result reports `suv_factor`
and `decay_seconds`. If a header is missing or implausible, or the images lack
attenuation or decay correction, the conversion is refused. The development
version also refuses a long-lived tracer such as zirconium-89 when the injection
time has no date and the injection could have been on an earlier day. Pass
`pet_units: "source"` to keep the stored values. Models that declare SUV input also
refuse a PET NIfTI whose values are too high to be SUV.

Slices must share pixel spacing and orientation. Each slice in a stack needs a
patient position within 0.001 mm of its output grid point. For a single slice,
conversion uses `SpacingBetweenSlices` when available, then `SliceThickness`
(unreleased; 0.17.0 uses 1 mm).
DICOM conversion uses SimpleITK and pydicom, and DICOM SEG export adds highdicom;
all three install with `medmlx[all]` or `medmlx[dicom]`.

After a segmentation run, `export_dicom_seg` writes a 3D NIfTI mask as a bit-packed
`BINARY` DICOM Segmentation (`.dcm`) file referencing the source DICOM series. It
verifies exact voxel-to-world alignment without resampling (permuting or flipping axes
losslessly when needed), maps label names from `job_id` or `model_id` to SNOMED CT
category, type and laterality codes, and refuses to replace an existing file.

For multiframe NIfTIs, `frame` selects the zero-based frame to measure or preview.
The summary includes the full canonical shape and the selected frame.
For NIfTI masks, `bbox_ijk` and `centroid_ijk` use the same canonical RAS voxel
grid as `slice_index`. Each bounding range includes the start and excludes the
end. Reorient the mask to RAS before using these indices to crop it.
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

By default, one model runs at a time across MedMLX sessions under the same
Mac user account. A second run returns `busy`. Use `runtime_info` to see
the active run. The run registry is `~/.cache/medmlx/.runs` even when you move
the weights cache (on 0.17.0 it moves with `MEDMLX_ASSET_CACHE`). If you set
`MEDMLX_RUN_REGISTRY`, use the same directory in every session.
`MEDMLX_MAX_RUNS` raises this limit. Downloads can run alongside inference.

Readiness reports `fits: false` when the expected peak exceeds available
memory, but still allows the run. The estimate uses the larger of the model's
declared peak and the highest measured peak for its installed package version.
Measurements cover MLX allocations in decimal GB; allow additional memory for
preprocessing, macOS and other applications.

Each successful worker reports `measured_peak_memory_gb`. Peaks are saved in
`~/.cache/medmlx/peaks.json` (`MEDMLX_PEAKS` overrides the path).
`describe_model`, `model_readiness`, `check_run` and `runtime_info` expose the
declared, measured and effective peaks, plus `peak_memory_source`.

## Readiness and jobs

`model_readiness` checks installed models, all of them when `model_ids` is
omitted. Its `runtime_ready` means the provider/import checks and the Metal check
passed; it does not validate a run. `check_run` checks one run of one model.
Its `run_ready` is `false` for a known blocker. It is `true` when every check
passed: the runtime and Metal, argument binding, input and weight paths, weights
supplied as `weights_path` or already cached, and readable NIfTI or DICOM
headers for every scan. It is `null` when no blocker was found but something
could not be checked, such as weights the run would download
first. `weights` reports where the weights come from (`argument`, `cache`,
`download` or `manual`), and `image_checks` reports the scan geometry when available. No
check runs the model or proves that weights and images are compatible.

`run_model` checks the
signature and Metal before starting a worker; the provider then validates image
contents, geometry, checkpoint compatibility and output paths during execution.

Tool errors carry a code and a next step, for example
`invalid_arguments: ...` followed by `Next: Call describe_model for the runner's
parameter names.` The codes are `unknown_model`, `unknown_job`,
`unknown_session`, `invalid_arguments`, `manual_setup`, `busy`, `output_busy`,
`metal_unavailable`, `missing_dependency`, `path_outside_root`,
`filesystem_error` and `runtime_error`. In the development version, resource
reads return the same codes and next steps; 0.17.0 reports only that the
resource could not be created.

Jobs have states `running`, `completed`, `failed`, or `cancelled`. `get_job`
accepts `wait_seconds` from 0 to 60; its default is 30 (pass `0` for an instant
poll). It returns a log tail and, once available, a result or error. `list_jobs`
lists the server's jobs, and `cancel_job` stops a running worker and its child
processes. In stdio mode, each client starts its own server, and disconnecting
cancels active workers and removes temporary control files. In the development
version, cancelling `open_session` or disconnecting during it or `close_session`
stops the session's worker at once. A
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
| `runtime_info` | Optional `include_packages` | Report the server root, platform, MLX/Metal status, available memory and every MedMLX run holding memory on this Mac. Set `include_packages` to add runtime packages, their versions and models, and discovery errors. |
| `list_models` | Optional `task`, `family`, `query`, `output_label`, `cohort`, `modality`, `available_inputs`, `dicom_dir`, `fits_memory`, `cached`, `trainable`, `limit`, `offset`, `verbose` | Search metadata and labels with `query`. Require a full label name with `output_label`. [Filter by available scans](#match-available-scans) or [match a DICOM folder](#match-a-dicom-folder). |
| `recommend_models` | `goal`, optional `modality`, `available_inputs`, `dicom_dir`, `task`, `fits_memory`, `cached_only`, `limit` | Rank installed models by goal, available scans and resource requirements. Supply either `available_inputs` or `dicom_dir`. |
| `describe_model` | `model_id` | Show the runner's parameters, instructions, all declared `input_requirements`, `labels`, `example_arguments` and peak memory. |
| `model_readiness` | Optional `model_ids`, `limit`, `offset`, `only_unready`, `full` | Check that models are installed and Metal works; returns a compact summary plus a paginated page when `model_ids` is omitted. |
| `check_run` | `model_id`, `arguments` | Check a run's arguments, input and weight paths, required weights, and NIfTI or DICOM headers without running the model. |
| `setup_model` | `model_id` | Download a model's pinned weights as a job; the result gives the `weights_path` folder. |
| `run_model` | `model_id`, `arguments` | Start a supervised worker and return its job record. |
| `run_cohort` | `model_id`, `cases`, optional `preparation`, `batch_size`, `checkpoint_dir`, `resume`, `retry_failed`, `csv_path` | Run ordered batches of 1 to 256 cases per model load and return the job record. |
| `open_session` | `model_id`, optional `preparation`, `idle_timeout_seconds` | Load a model for repeated calls and return a session ID. The idle timeout defaults to 300 seconds. |
| `session_step` | `session_id`, optional `method`, `arguments` | Call a method on the loaded model. The default method is `run`. |
| `close_session` | `session_id` | Unload the model and free its GPU memory. |
| `get_job` | `job_id`, optional `wait_seconds` | Get a job's state, log tail, and eventual result or error. |
| `list_jobs` | None | List the server's jobs. |
| `cancel_job` | `job_id` | Stop a running job and its child processes. |
| `list_dicom_series` | `directory`, optional `recursive` | List series with modality, description, file count, acquisition metadata and review notes; set `recursive` for nested exports and each series's `folder`. |
| `convert_dicom` | `directory`, `output_path`, optional `series_uid`, `pet_units` | Convert one DICOM image series to a new NIfTI file, with PET as SUV. |
| `export_dicom_seg` | `mask_path`, `dicom_dir`, `output_path`, optional `series_uid`, `model_id`, `job_id`, `series_description`, `algorithm_type` | Export a 3D NIfTI mask as a new bit-packed `BINARY` DICOM SEG (`.dcm`) file. |
| `discover_cohort` | `model_id`, `directory` | Check nested DICOM studies for missing scans, ambiguous series and grid mismatches. |
| `prepare_cohort` | `model_id`, `directory`, `output_dir` | Convert eligible studies and write [run arguments](workflows.md#prepare-a-dicom-cohort) in a new directory. |
| `list_cases` | `arguments`, optional `skip_incomplete` | [Build cohort cases](workflows.md#list-cases-from-a-folder) from files that share a `{case}` naming pattern. |
| `evaluate_cohort` | `cases`, `output_dir`, optional `reference`, `job_id`, `role`, `labels`, `tolerance_mm` | [Score 3D masks](workflows.md#score-masks-against-references) against reference masks and export CSV and JSON. |
| `qc_cohort` | `cases`, `output_dir`, optional `job_id`, `role`, `channel`, `rules`, `allow_empty` | [Review 3D segmentations](workflows.md#review-segmentation-masks) and export measurements and flagged overlays. |
| `summarize_output` | `path`, optional `model_id`, `job_id`, `frame`, `image_path` | Report geometry, intensities or label volumes for NIfTI files and pixel counts for PNG masks. |
| `preview_output` | `path`, optional `image_path`, `model_id`, `job_id`, `frame`, `axis`, `slice_index`, `montage`, `window`, `focus_label`, `grid_overlay` | Return a PNG and the output summary. Select a slice, a montage or a label to inspect. |

If models are missing, call `runtime_info` with `include_packages` and check the
installed family and `discovery_errors`. If a run is blocked, inspect
`runtime_info`, the `check_run` reason and setup hint, and the job's error and log tail.

The server also exposes MCP resources (`medmlx://models`, `medmlx://models/{model_id}`,
`medmlx://jobs/{job_id}`) and workflow prompts (`segment-ct`, `measure-organ`,
`prepare-cohort`, `review-mask`, `register-scans`, `radiomics-workflow`).

## Cohort jobs

[Prepare a DICOM cohort](workflows.md#prepare-a-dicom-cohort) with
`discover_cohort` and `prepare_cohort`. [Review the masks](workflows.md#review-segmentation-masks)
with `qc_cohort`.

### Required and optional arguments for `run_cohort`

The MCP tool `run_cohort` requires `model_id` and a nonempty `cases` array.
For `nnunet-liver`, give each case an abdominal CT in Hounsfield units
(`image_path`) and its own `output_dir`. There is no cohort-wide `output_dir`.
A unique string `case_id` is optional.

This request segments two CT scans after the MCP session has initialized.
If your client asks only for tool arguments, pass the object in `params.arguments`.

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "tools/call",
  "params": {
    "name": "run_cohort",
    "arguments": {
      "model_id": "nnunet-liver",
      "cases": [
        {"image_path": "ct-a.nii.gz", "output_dir": "out-a"},
        {"image_path": "ct-b.nii.gz", "output_dir": "out-b"}
      ]
    }
  }
}
```

Each output directory receives a `mask.nii.gz` with liver (1) and cancer (2)
labels. Optional job settings go alongside `model_id` and `cases`.

- `preparation` supplies model loader arguments, such as
  `{"precision": "fast-fp32"}` for `nnunet-liver`. `batch_size` sets the number
  of cases per load (1–256, default 256).
- `csv_path` saves a table of successes, failures and model results.
- To save each outcome, add `"checkpoint_dir": "study-state"` to the initial
  request. Start with a new or empty directory.
- To resume after cancellation or interruption, repeat `run_cohort` with the
  same `model_id`, ordered `cases`, settings and `checkpoint_dir`. Add
  `"resume": true` to run unfinished cases. To retry failed cases too, correct
  their inputs in place and use `"retry_failed": true` instead. Both options
  require saved checkpoints.

Poll `get_job` with the `job_id` from each `run_cohort` call. To cancel a
running cohort, call `cancel_job` with that ID and wait for the worker to stop.

The `progress` field reports counts, percent, batch number and `eta_seconds`.
The estimate starts after the first new case finishes. Check `result.failed`
even when the job completed.

With `--restrict-root`, the server copies each finished case's outputs, and the
checkpoint folder when set, back to the root when it finalizes the job,
including after cancellation or a worker crash.

## Files and permissions

`--root` sets the working directory for relative paths. Add `--restrict-root`
to reject input and output paths outside it; managed weight caches remain
accessible. Runners use the operating system's permissions and may download
assets. Results and logs are returned to the MCP client.

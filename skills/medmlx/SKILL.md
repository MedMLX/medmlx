---
name: medmlx
description: Choose and run medical imaging models locally on Apple Silicon with MedMLX. Use for CT or MRI segmentation, detection, registration, volume measurements, radiomics, or batch analysis of DICOM and NIfTI studies on a Mac.
---

# Medical imaging on Apple Silicon

Use the [MedMLX MCP server](https://medmlx.org/mcp/) or the `medmlx` CLI.
If MedMLX is missing, [set up uv](https://medmlx.org/get-started/) and
install the Python package.

```sh
uv tool install --python 3.13 "medmlx[all,mcp]"
```

Check Metal, package versions and memory with `runtime_info` (on MedMLX 0.17.0,
memory is in `memory_status`), or with `medmlx runtime` and `medmlx memory`.
Use the installed tool schemas or `--help` for optional arguments. Relative
paths start at the server root or the CLI working directory.

Keep scans, masks and identifiers local. MCP returns tool results to the client.
Use neutral case IDs and filenames. Keep sensitive headers, logs and previews
out of remote agent sessions.

## Choose a model by the requested output

Search the installed catalog with `list_models` or `medmlx models`. Start with
the anatomy and modality. Use `query` for partial names and `output_label` for
a complete label. If an exact search is empty, broaden it with `query` and
inspect `matched_labels`. When MCP reports `has_more=true`, advance `offset`
by the page size.

```sh
medmlx models --modality MRI --query hippocampus
medmlx describe synthseg
```

For bilateral hippocampal volumes, choose `synthseg`. Its `volumes.csv`
has separate `left hippocampus` and `right hippocampus` columns.
`nnunet-msd-hippocampus` separates anterior and posterior regions.
For chest CT, `lung-nodule` returns candidate boxes and scores while
`totalsegmentator-lung-nodules` produces a mask.

- For a plain-language goal, use `recommend_models` or `medmlx recommend`
  with `--format json` in the CLI. Review `unmatched_terms` even for the
  top result. Use `describe_model` or `medmlx describe` to verify the
  requested anatomy and output against the summary, labels and parameters.
  If recommendations are empty, report any `uncovered_terms` and check
  `missing_terms` for each entry in `partial_matches`. If needed, use
  `list_models` or `medmlx models` with a short anatomy or output query
  and fewer filters. Recheck input requirements before choosing.
- For change over time in one patient, use `compare-scans` with `baseline_path`
  and `followup_path`. Add `lesions` and `modality` to follow separate lesions.
  Check `aligned_baseline.nii.gz` before accepting the lesion pairs.
- Match every scan in one declared `input_requirements` option, including
  sequences, phases, units and any shared grid. Filters such as `available_inputs`
  or `dicom_dir` skip models without declared requirements. Check `unmatched_inputs`,
  `discovery_errors` and the [catalog](https://medmlx.org/models/) before ruling
  out a model. Skip cases missing required scans and name the missing inputs.
- For DICOM, inspect `list_dicom_series` (`medmlx dicom-series`). Resolve
  ambiguous series within the study before `convert_dicom` (`medmlx convert-dicom`).
  For nested studies use `discover_cohort` and `prepare_cohort` (CLI
  `discover-cohort` and `prepare-cohort`). The report's `execution` field
  selects `run_cohort` or individual `run_model` calls. Account for studies
  omitted from the manifest.

## Check and run

Choose a new output directory for each stage. Pass the model ID and arguments to
`check_run` or `medmlx check`. If `run_ready` is false, fix the blocker. If
null, resolve any unchecked inputs. For the sample CT, use `mode=fast` with
`totalsegmentator` or with `measure` and `preset=liver`. Let `run_model` fetch
the 66 MB of weights if that download is the only pending check
(`weights.source=download`). For other MCP downloads, use `setup_model`
and recheck after it succeeds. The CLI can download weights on first use or
in advance with `medmlx setup MODEL_ID`. A passing header check cannot confirm
that a mask contains the requested label.

Run with the checked arguments using `run_model` or `medmlx run`. Keep the MCP
session open and poll `get_job` with each setup, run or cohort `job_id` until
it completes, fails or is canceled. Check errors, including `outputs_error`.
Pass only verified files from a successful run to the next stage. Match the
output role, units and coordinate system to the next model's inputs.

## From segmentation to radiomics

For a CT in Hounsfield units without a mask, check the requested structure
names against `medmlx describe totalsegmentator`. Pass a list to
`segment-radiomics` for one CSV row per structure.

```sh
medmlx check segment-radiomics image_path=ct.nii.gz \
  'structure:=["spleen","pancreas"]' case_id=A output_dir=A-roi
```

After checking, replace `check` with `run`. Match each row of `features.csv`
to its case, structure and label in `mask.nii.gz`. Review the mask on the
source CT before accepting the features. Keep `features.json` with the CSV.

For an existing mask or a different segmenter, verify that the integer
mask and image belong to the same acquisition, have matching shapes and
affines, and align anatomically. Confirm the target labels in the voxel data.
Run `mlxradiomics` once per label in a separate output directory.

```sh
medmlx check mlxradiomics image_path=ct.nii.gz mask_path=A-roi/mask.nii.gz \
  label=1 output_dir=A-label-1
```

Use the segmentation's label map. In this mask, run label 1 (spleen), then
check and run label 7 (pancreas) in `A-label-7`. Add the case ID, structure
and label to each `features.csv` row before combining them. Record resampling,
normalization and intensity binning settings.

## Run and review a cohort

Check cohort support with `list_models` (`cohort=true`) or `medmlx models --cohort`.
For models without a cohort loader, run each case separately. Give each study
a unique `case_id` and output directory. For example, save the two brain MRI
cases below as `cases.json`.

```json
[
  {"case_id":"t1","image_path":"t1.nii.gz","output_dir":"t1-brain"},
  {"case_id":"t2","image_path":"t2.nii.gz","output_dir":"t2-brain"}
]
```

For a folder of scans, `list_cases` or `medmlx cases` builds this list from a
pattern such as `image_path=scans/{case}.nii.gz output_dir=results/{case}`.

Check each case with its runner arguments, omitting the cohort's `case_id`.
The CLI requires a model ID and `--cases`.

```sh
medmlx cohort synthseg --cases cases.json > job.json
```

For MCP, `run_cohort` requires `model_id` and `cases`. Set `model_id` to
`synthseg` and pass the array itself as `cases`. Keep `output_dir` inside
each case.

- To save progress, choose a new or empty `checkpoint_dir` (`--checkpoint-dir`)
  on the first run. A status CSV is optional. Set `csv_path` (`--csv`) to save one.
- Inspect `result.failed` and each case's `ok` even when the job completed.
  The CLI exits 1 on a case failure.
- To continue a checkpointed run, reuse its checkpoint directory, case list,
  order and settings. After an interruption, run `medmlx cohort` with
  `--resume` or call MCP `run_cohort` with `resume=true` for unfinished cases.
  To include failed cases too, correct their inputs in place and use
  `--retry-failed` in the CLI or `retry_failed=true` in MCP instead. Leave any
  status CSV intact and save the new job report separately.
- For 3D NIfTI masks, use `qc_cohort` or `medmlx qc-cohort` with a new output
  directory. For existing or resampled masks, supply `case_id`, `image_path`
  and `mask_path` on the same grid. For SynthSeg, pair `resampled_input.nii.gz`
  with `mask.nii.gz` and review the model's `qc.csv`. Read soft volumes in mm³
  from `volumes.csv`. When masks share the original input grid, QC can also use
  the original cases with the completed job ID (CLI `--job job.json`).
  Inspect flagged overlays locally.
- To score masks against reference labels, use `evaluate_cohort` or
  `medmlx evaluate`. Report `missed` and `false_positive` counts with the
  distances, which leave those cases out. Map differing label values with `labels`.
- Join measurements from each case's output files to the case list by ID.
  Keep one row per requested case and region. The two MRIs yield four rows,
  one per side per scan. Leave failed or missing measurements blank and give
  the reason. Flag results awaiting review.
  Return the table, units, model IDs, settings and paths with counts of
  completed, failed and unprocessed cases.

# Workflows

Use the [sample CT](../README.md#segment-a-sample-ct) for the radiomics examples.

## Command arguments

- `KEY=VALUE` pairs take the argument names `describe` lists. Values are converted to the
  declared types. Pass lists and other JSON values as `KEY:=JSON`, for example
  `points:='[[120, 140, 60]]'`. `--arguments FILE` reads them from a JSON file.
- Relative paths resolve against the current folder, or against `--root`.
- `check` verifies Metal, arguments and input paths. A known blocker returns exit code 1.

## Call MedMLX from an app

Run `uv add "medmlx[segment]"` in your project, then run
`uv run medmlx setup mlx-segment-ct` before this example. It requires
cached weights. Start in the folder with the [sample CT](../README.md#segment-a-sample-ct)
and use a new output directory for each run.

```python
import medmlx

args = {"image_path": "ct.nii.gz", "output_dir": "app-mask"}
check = medmlx.check_run("mlx-segment-ct", **args)
if check["run_ready"] is not True:
    raise RuntimeError(check["reason"] or "Check inputs and weights")

result = medmlx.run("mlx-segment-ct", **args)
print(result.outputs["mask"])
```

`False` means a known blocker. `None` means an incomplete check, for
example when weights need downloading. A successful check can still
miss a mismatch between a model and its input.

**CLI wrappers** can pipe standard output to read the check as JSON.
Require both exit code 0 and `run_ready` set to `true`. Uncached weights
can give exit code 0 with `run_ready` set to `null`.

```sh
uv run medmlx check mlx-segment-ct image_path=ct.nii.gz output_dir=app-mask
```

**DICOM apps** can call `medmlx.list_dicom_series("scans", recursive=True)`
and let the user select an acquisition, including series in nested export
folders. Pass the selected row to this function to recheck the series before
conversion. Use the returned path as `image_path`.

```python
def convert_selected(row):
    result = medmlx.convert_dicom(
        row["folder"], "selected.nii.gz",
        series_uid=row["series_uid"], expected_series=row,
    )
    return result["output_path"]
```

## Segment organs and extract radiomics

Install the `segment` and `vision` extras. Run `medmlx describe segment-radiomics` to check your installation.

```sh
medmlx run segment-radiomics image_path=ct.nii.gz structure=liver output_dir=liver-radiomics
```

The new output directory contains the source-grid mask, a feature CSV and a JSON report.
For several structures, pass a list. Each CSV row contains the case ID, structure name,
mask label and features. The case ID defaults to the input filename stem.

```sh
medmlx run segment-radiomics image_path=ct.nii.gz 'structure:=["liver","spleen"]' case_id=case01 output_dir=organ-radiomics
```

Use `params_path=settings.yaml` to select features and extraction settings.

For a study, list the scans in `cases.json` and run them as a [cohort](#run-a-cohort).
TotalSegmentator loads once per batch, and `study.csv` holds every scan's features.

```json
[
  {"case_id": "CT-A", "image_path": "ct-a.nii.gz", "structure": ["liver", "spleen"], "output_dir": "out-a"},
  {"case_id": "CT-B", "image_path": "ct-b.nii.gz", "structure": ["liver", "spleen"], "output_dir": "out-b"}
]
```

```sh
medmlx cohort segment-radiomics --cases cases.json --checkpoint-dir study-state --csv study.csv
```

Each scan is one row. Feature columns are named `features.liver.original_firstorder_Mean`, or
`features.original_firstorder_Mean` when `structure` is a single name.

## Measure organ and lesion volumes

`measure` calculates exact 3D volume, RL x AP x SI extents, axial longest and
perpendicular short diameters, 3D maximum diameter, volume-equivalent sphere
diameter, connected components and optional intensity statistics. Each run writes
`measurements.json`, `measurements.csv`, `report.txt` and an orthoview `preview.png`
into a new output directory.

Run a clinical preset on a scan to segment and measure in one command:

```sh
medmlx run measure image_path=prostate_t2.nii.gz preset=prostate psa=6.5 output_dir=prostate-measure
medmlx run measure image_path=abdomen_ct.nii.gz preset=kidneys height_cm=175 output_dir=kidneys-measure
medmlx run measure image_path=head_ct.nii.gz preset=hemorrhage output_dir=bleed-measure
medmlx run measure image_path=chest_ct.nii.gz preset=effusion output_dir=effusion-measure
medmlx run measure image_path=abdomen_ct.nii.gz preset=spleen output_dir=spleen-measure
medmlx run measure image_path=abdomen_ct.nii.gz preset=liver output_dir=liver-measure
```

- `prostate` runs `nnunet-promise12` and reports PSA density (`ng/mL^2`) when `psa` is given.
- `kidneys` segments both kidneys and renal cysts with `totalsegmentator`, reports total kidney
  volume (TKV), and computes height-adjusted TKV (`mL/m`) when `height_cm` is given.
- `hemorrhage` runs `totalsegmentator-cerebral-bleed` and reports exact volume, focus count and
  a per-focus ABC/2 reference.
- `effusion` runs `totalsegmentator-pleural-effusion` and splits pleural effusion into right and
  left hemithorax volumes plus pericardial volume.
- `spleen` and `liver` run `totalsegmentator` and report exact volume, craniocaudal length and
  reference indices (splenic index from craniocaudal length and the two perpendicular axial diameters, or lesion burden when a tumor label is present). A mask whose labels match no preset target raises an error asking for `labels` or `model_id`.

Pass `model_id` to run any installed segmentation model instead of a preset default, or pass
`mask_path` to measure an existing NIfTI mask without running inference:

```sh
medmlx run measure image_path=ct.nii.gz model_id=totalsegmentator 'classes:=["liver","spleen"]' output_dir=organs-measure
medmlx run measure mask_path=mask.nii.gz image_path=ct.nii.gz model_id=totalsegmentator output_dir=existing-measure
```

`measure` also supports `medmlx cohort` and `medmlx.open_session` so a segmentation model stays
loaded across a study and cohort CSV export captures each case's clinical summary.

## Train nnU-Net

`medmlx train nnunet --arguments train.json` streams progress to stderr. For example,
a dataset with cases named `case0` through `case3` can use this training file.

```json
{
  "dataset_dir": "dataset", "model_dir": "model", "work_dir": "training",
  "device": "mlx", "configuration": "2d", "epochs": 10,
  "split": {
    "mode": "explicit", "training_case_ids": ["case0", "case1", "case2"],
    "validation_case_ids": ["case3"]
  }
}
```

Press Ctrl-C once to request a stop. The command waits for the trainer and reports
the saved epochs. Run `medmlx train nnunet --arguments train.json --resume` with
the same working directory and settings to continue from the saved checkpoint.

## Inspect a result

```python
import medmlx

result = medmlx.run(
    "mlx-segment-ct",
    image_path="ct.nii.gz",
    output_dir="segment-ct",
    root="/path/to/medmlx-work",
)
result.outputs["mask"]    # path by role
result.artifacts["mask"]  # kind, coordinate space and labels of that file
result.summarize("mask")  # each label's name, voxel count and volume in mL
result.export_dicom_seg("mask", "dicom-dir", "out/seg.dcm")  # DICOM SEG for PACS or Slicer
```

`result.job` holds the full job record, including `log_tail`.

## Run directly on a DICOM folder

Pass a DICOM series folder as any image input to `medmlx run`, `medmlx.run()`, `medmlx cohort`,
`medmlx.open_session`, or MCP `run_model` / `run_cohort`. Install `medmlx[dicom]` or `medmlx[all]`
for `SimpleITK`, `pydicom`, `highdicom`, and `nibabel`.

```sh
medmlx run measure image_path=ct-dicom preset=spleen output_dir=spleen-measure
```

MedMLX converts the series in a temporary workspace, runs inference and volumetry, and writes
`seg.dcm` beside `mask.nii.gz`. The completed result exposes the DICOM SEG under
`result.outputs["dicom_seg"]` and `result.artifacts["dicom_seg"]`.

```python
import medmlx

result = medmlx.run(
    "measure",
    image_path="ct-dicom",
    preset="spleen",
    output_dir="spleen-measure",
)
result.outputs["mask"]       # spleen-measure/mask.nii.gz
result.outputs["dicom_seg"]  # spleen-measure/seg.dcm
```

- When a folder contains several series, MedMLX lists the UIDs and asks for `series_uid`. Pass
  `--series-uid UID` (or `series_uid=UID` on the CLI, `series_uid="UID"` in Python, or a per-case
  `"series_uid"` entry in `cases.json`). Multi-channel inputs (`image_paths`) accept a mapping
  keyed by channel name.
- Empty segmentation masks complete normally without writing `seg.dcm` and record the skip reason
  in `result.details["dicom_seg_skipped"]`.
- NIfTI inputs keep their existing behavior and do not write `seg.dcm`.

## Export a mask as DICOM SEG

Export any 3D NIfTI segmentation mask aligned to its source DICOM series as a
bit-packed `BINARY` DICOM Segmentation (`.dcm`) file. Install `medmlx[dicom]`
or `medmlx[all]` for `highdicom`, `pydicom`, `SimpleITK` and `nibabel`.

```sh
medmlx export-dicom-seg mask.nii.gz dicom-dir seg.dcm --model-id totalsegmentator
```

Python exposes `medmlx.export_dicom_seg`, `RunResult.export_dicom_seg` and
`CaseResult.export_dicom_seg`; MCP exposes `export_dicom_seg`. MedMLX aligns
reoriented masks by exact axis permutation and flips without resampling, maps
label names to SNOMED CT codes and laterality, defaults standalone masks to
`MANUAL` provenance (or `AUTOMATIC` when tied to a run or `model_id`), and
refuses to overwrite an existing file.

## Reuse a model across cases

For cases that arrive individually, open a session and submit each case to the
same worker. The loader runs once and the worker releases its weights on exit.

```python
import medmlx

with medmlx.open_session("flexible-unet") as model:
    for frame, destination in incoming_frames:
        case = model.submit(image_path=frame, output_dir=destination)
        print(case.outputs if case.ok else case.error)
```

## Prepare a DICOM cohort

For [a folder of studies](mcp.md#prepare-a-dicom-cohort), check which
studies have all three renal CT phases on the same grid. Review the report
before converting eligible studies into a new directory.

```sh
medmlx discover-cohort segresnet-renal-cect studies
medmlx prepare-cohort segresnet-renal-cect studies prepared
```

Python and MCP expose `discover_cohort` and `prepare_cohort`. Preparation writes
NIfTI files and a list of run arguments. Inference is a separate step.

## Run a cohort

Submit the full list of cases to a model with a cohort loader. MedMLX processes
them in order and loads the model once per batch of up to 256 cases. Set
`batch_size` to use smaller batches. A failed case leaves the rest of the run
intact.

```python
import medmlx

with medmlx.start_cohort(
    "nnunet-liver",
    cases=[
        {"case_id": "CT-A", "image_path": "ct-a.nii.gz", "output_dir": "out-a"},
        {"case_id": "CT-B", "image_path": "ct-b.nii.gz", "output_dir": "out-b"},
    ],
    checkpoint_dir="study-state",
    csv_path="study.csv",
) as cohort:
    for event in cohort.progress():
        print(event["percent"], event["failed"], event["eta_seconds"])
    for case in cohort.wait().cases:
        print(case.case_id, case.outputs if case.ok else case.error)
```

For the CLI, save the array above as `cases.json`. Progress goes to standard
error as JSON lines. Standard output holds the final JSON result. The command
exits with code 1 if any case failed.

```sh
medmlx cohort nnunet-liver --cases cases.json --checkpoint-dir study-state --csv study.csv --progress
```

Checkpoints and CSV export are optional. Use a separate output location for
each case and an empty checkpoint directory for a new study. MedMLX saves each
outcome as it finishes. Exiting the Python context early cancels the worker.

- After an interruption, repeat the command with `--resume` (`resume=True`).
  MedMLX runs unfinished cases and retains recorded failures.
- To retry failures, correct their inputs in place and use `--retry-failed`
  (`retry_failed=True`). This also runs any unfinished cases.
- Keep the same case list, order and model settings. Resume checks file sizes
  and modification times for explicit weights and completed cases' inputs and
  outputs. Missing outputs put the case back in the queue. Detected changes
  stop the run for review.

The CSV has one row per case in input order. It includes the unique string
`case_id` (or the zero-based index), status, attempt count, cumulative case
time in seconds, errors, output paths, radiomics features and measurements the
model reports.
Nested results become columns such as `details.volume_ml`. Lists stay in JSON
cells. A resumed run can update its own unchanged CSV. Choose another filename
to keep an edited copy.

## Review segmentation masks

With the `all` extra, [check a cohort of 3D NIfTI masks](mcp.md#review-segmentation-masks)
against their source images. Save the completed cohort job and reuse the
same case list.

```sh
medmlx cohort nnunet-liver --cases cases.json > job.json
medmlx qc-cohort --cases cases.json --job job.json --output-dir review
```

Python and MCP expose `qc_cohort`. The new directory contains measurements
in `qc.csv`, the full report in `qc.json` and PNGs for flagged cases with
compatible grids. To review existing files directly, omit `--job` and give
each case an `image_path` and a `mask_path`.

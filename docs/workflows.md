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

**DICOM apps** need the `dicom` extra. Run `uv add "medmlx[segment,dicom]"`
in the project. Call `medmlx.list_dicom_series("scans", recursive=True)`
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

MedMLX converts PET in Bq/mL to body-weight SUV. Both `ADMIN` and `START` decay
correction require the injected dose and patient weight. For `START`, MedMLX
also uses the tracer half-life, injection time and scan timing to calculate
the decayed dose. Pass `pet_units="source"` to keep the source values.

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
Use the same `params_path` for every scan in a cohort. Check the settings in
each feature report before combining rows. Changing the interpolation grid
or spline boundary can change feature values.

For a study, list the scans in `cases.json` and run them as a [cohort](#run-a-cohort).
TotalSegmentator loads once per batch.

```json
[
  {"case_id": "CT-A", "image_path": "ct-a.nii.gz", "structure": ["liver", "spleen"], "output_dir": "out-a"},
  {"case_id": "CT-B", "image_path": "ct-b.nii.gz", "structure": ["liver", "spleen"], "output_dir": "out-b"}
]
```

```sh
medmlx cohort segment-radiomics --cases cases.json
```

The CLI requires only the model ID and `--cases`. Add `--checkpoint-dir study-state`
to save progress or `--csv study.csv` for a combined table. Both flags are optional.

The combined CSV has one row per scan. Feature columns are named
`features.liver.original_firstorder_Mean`, or `features.original_firstorder_Mean`
when `structure` is a single name.

## Export brain region volumes from T1 MRI to CSV

Use [SynthSeg](https://github.com/MedMLX/synthseg-mlx) with one 3D NIfTI scan per
case, such as `scans/sub-01_T1w.nii.gz` and `scans/sub-02_T1w.nii.gz`.

```sh
medmlx cases --model synthseg 'image_path=scans/{case}_T1w.nii.gz' 'output_dir=results/{case}' > cases.json
medmlx cohort synthseg --cases cases.json --csv brain-volumes.csv
```

`brain-volumes.csv` has one row per `case_id`. Check `status` and use rows marked
`succeeded`. SynthSeg reports soft volumes in mm³, with separate columns such as
`details.volumes_mm3.left hippocampus` and `details.volumes_mm3.right hippocampus`.
Each case folder also contains `volumes.csv` and `qc.csv`.

## Measure organ and lesion volumes

`measure` calculates exact 3D volume, RL x AP x SI extents, axial longest and
perpendicular short diameters, 3D maximum diameter, volume-equivalent sphere
diameter, connected components and optional intensity statistics. Each run writes
`measurements.json`, `measurements.csv`, `report.txt` and an orthoview `preview.png`
into a new output directory. The mask and any accompanying scan need a coded
NIfTI sform or qform. Axial and 3D diameters span foreground voxel centers.
Extents include the full width of the outer voxels.

**Version differences.** Version 0.17.0 also accepts files without a coded
transform, leaves tumors out of kidney volume, reports an unlabeled prostate zone
as zero and takes the effusion midline from the lungs alone. The description here
is the development version.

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
  With a zonal mask, the central gland and transition zone are separate measurements.
  A zone without a label is unavailable.
- `kidneys` segments both kidneys and renal cysts with `totalsegmentator`, reports total kidney
  volume (TKV), and computes height-adjusted TKV (`mL/m`) when `height_cm` is given.
  TKV includes labeled renal cysts and tumors. Side totals require side-specific labels.
- `hemorrhage` runs `totalsegmentator-cerebral-bleed` and reports exact volume, focus count and
  a per-focus ABC/2 reference.
- `effusion` runs `totalsegmentator-pleural-effusion` and splits pleural effusion into right and
  left hemithorax volumes plus pericardial volume. The midline uses the combined span of
  lung and pleural fluid when it crosses the image center, otherwise the image center.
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

## Compare two scans of one patient

Use `medmlx run compare-scans` to measure change between a baseline CT
(`baseline_path`) and a follow-up CT (`followup_path`). Choose a new
`output_dir` for each comparison. The liver preset segments both scans with
TotalSegmentator. Install the `segment` group for this preset. For lesion
matching, add `vision` for uniGradICON. Both are included in `medmlx[all]`.

```sh
medmlx run compare-scans baseline_path=january.nii.gz followup_path=june.nii.gz \
  preset=liver output_dir=liver-change
```

To track individual liver tumors, select the `cancer` label of `nnunet-liver`.
Lesion matching needs both scans and their `modality`.

```sh
medmlx run compare-scans baseline_path=january.nii.gz followup_path=june.nii.gz \
  model_id=nnunet-liver lesions=cancer modality=ct output_dir=tumor-change
```

Both commands write `baseline_mask.nii.gz` and `followup_mask.nii.gz`.
Use [`medmlx.evaluate_cohort`](#score-masks-against-references) to score each
mask against its own reference. Scans can also be DICOM folders. MedMLX
rejects two DICOM scans with different PatientIDs.

If you already have masks with the same label definitions, compare their
volumes without running segmentation.

```sh
medmlx run compare-scans baseline_mask_path=january-mask.nii.gz \
  followup_mask_path=june-mask.nii.gz output_dir=mask-change
```

Try the [paired masks from Longitudinal-CT case `006f52e910`](longitudinal-ct.ipynb).
The labeled volume drops from 22.815 to 1.458 mL. Run the example with masks
alone, then add both scans to check the match and compare mean CT values.

MedMLX measures each mask on its own grid. The development version also accepts
NIfTI-2 scans for lesion matching and keeps the axis order on scans near 45
degrees. To match lesions, each mask must
share its scan's grid. The two scans can have different spacing and coverage.

**Version differences.** The development version saves each mask's dimensions
and voxel-to-world transform in `comparison.json` under `mask_grids`. It applies
`min_lesion_ml` after pairing. Version 0.17.0 omits `mask_grids` and filters
small components before pairing. Use the same version for all cases in a study.

To pair lesions, uniGradICON aligns the baseline to the follow-up.
The warped scan, warped labels and displacement field must all match the follow-up
grid. If a grid check fails, inspect the voxel spacing, orientation and origin in
the source files before retrying. Copying a new affine onto the same voxel array
can move a lesion without moving its mask.

Lesions that overlap are paired, then the nearest ones within `max_distance_mm` (10 by
default), even if one of them lies just past the edge of the other scan. Each lesion gets one
status in `lesions.csv`. On the development branch, a row stays
in the report when any component on either scan reaches `min_lesion_ml`. Matching supports
up to 65,535 components per scan across the selected labels, before size filtering.

| Status | Meaning |
| --- | --- |
| `matched` | One lesion on each scan. |
| `merged`, `split`, `merged_and_split` | Several lesions became one, one became several, or both. |
| `new`, `resolved` | Present only on the follow-up or only on the baseline. |
| `outside_baseline_scan`, `outside_followup_scan` | The other scan covers less than half of the lesion's position. |

- `structures.csv` lists baseline volume, follow-up volume and change per structure. A
  structure cut off by the edge of a scan is marked in `at_scan_edge`, because its volume is
  incomplete.
- `report.txt` is a summary to read first. `comparison.json` holds every value.
- Open `aligned_baseline.nii.gz` over the follow-up scan to check the alignment before you
  rely on the lesion pairs.
- A change can come from the segmentation or the scan protocol. Review both masks.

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

From the run directory, overlay the mask on six coronal CT slices with a
soft-tissue window and a millimeter grid.

```bash
medmlx preview segment-ct/mask.nii.gz --image ct.nii.gz --output review.png \
  --axis coronal --montage 6 --window soft_tissue --grid-overlay
```

Use `--slice-index` in place of `--montage` for one slice. Both the slice
index and the optional `--frame` for a multiframe scan start at zero.
`--focus-label` isolates one integer label. Add `--overwrite` to replace
an existing PNG.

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

### Export liver volumes from DICOM CT scans to CSV

Use `medmlx[all]` for DICOM support and TotalSegmentator. Start in a new working
directory with one folder per case, such as `scans/CT-A/` and `scans/CT-B/`.
Keep the DICOM files directly inside each case folder.

```sh
medmlx dicom-series scans --recursive > series.json
medmlx cases --model measure 'image_path=scans/{case}' 'output_dir=results/{case}' > cases.json
```

Match each `folder` in `series.json` to its `image_path` in `cases.json`. Check
the modality and any `review` notes. If a folder contains several series, copy
the `series_uid` of the intended CT series into that case. For example, replace the
UID below with the one for CT-B.

```json
{"case_id":"CT-B","image_path":"scans/CT-B","series_uid":"1.2.3.4","output_dir":"results/CT-B"}
```

Save `{"preset":"liver"}` in `liver.json`. Keep the reviewed case list and preset
with the results.

```sh
medmlx cohort measure --cases cases.json --preparation liver.json --csv volumes.csv
```

Check `status` for each `case_id` in `volumes.csv`. For rows marked `succeeded`,
`details.summary.liver_volume_ml` gives the liver volume in milliliters (mL).
If a folder contains several series and you omit `series_uid`, that case fails.
The CLI exits with code 1 even if the job state is `completed`.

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

Check which studies in a folder supply every input a model needs. This example
looks for all three renal CT phases on the same grid. Review the report before
converting the eligible studies into a new directory.

```sh
medmlx discover-cohort segresnet-renal-cect studies
medmlx prepare-cohort segresnet-renal-cect studies prepared
```

Python and MCP expose `discover_cohort` and `prepare_cohort` with the arguments
`model_id`, `directory` and, for preparation, `output_dir`. The model must
declare `input_requirements`.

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

## List cases from a folder

Write one run's arguments with `{case}` in place of the case name. `medmlx cases` finds every
scan that fits and prints the case list for a [cohort](#run-a-cohort).

```sh
medmlx cases --model nnunet-liver image_path=scans/{case}.nii.gz output_dir=results/{case} > cases.json
```

`--model` checks the argument names. For a model with several inputs, use the pattern in
each of them. A folder per case works too, including DICOM folders.

```sh
medmlx cases --model nnunet-autopet output_dir=results/{case} \
  'image_paths:={"ct":"scans/{case}_0000.nii.gz","pet":"scans/{case}_0001.nii.gz"}' > cases.json
```

A case that lacks one of its inputs stops the command and is named. Add `--skip-incomplete`
to leave such cases out. Images and masks can share a folder, as `{case}.nii.gz` and
`{case}_mask.nii.gz`. Python and MCP expose `list_cases`, which takes the same patterns.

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

When your Python script exits a `with medmlx.start_cohort(...)` block early,
the context manager cancels the worker. It does not finish in the background.

### Run a cohort with `medmlx cohort`

The CLI requires a model ID and `--cases`. Save the case list as a JSON array
in `cases.json`. Give each scan its own output directory.

```json
[
  {"case_id": "CT-A", "image_path": "ct-a.nii.gz", "output_dir": "out-a"},
  {"case_id": "CT-B", "image_path": "ct-b.nii.gz", "output_dir": "out-b"}
]
```

```sh
medmlx cohort nnunet-liver --cases cases.json
```

Both `--checkpoint-dir` and `--csv` are optional arguments for a new run.
To resume unfinished cases later, start with a new or empty checkpoint
directory. MedMLX saves each outcome as it finishes.

```sh
medmlx cohort nnunet-liver --cases cases.json --checkpoint-dir study-state
```

Repeat `medmlx cohort` with the original checkpoint directory (`--checkpoint-dir`).
Add `--resume` (`resume=True`) for unfinished cases. MedMLX retains recorded failures.

To retry failed cases too, correct their inputs in place and use
`--retry-failed` (`retry_failed=True`) instead. Keep the original case list,
order and model settings for either command.

Optional flags include `--csv study.csv` for a results table and `--progress`
for JSON progress on standard error. Use `--preparation settings.json` for
model loader arguments and `--batch-size` for cases per load (1–256, default 256).
The CLI writes the final job as JSON to standard output and exits with code 1
if any case failed.

Resume checks file sizes and modification times for explicit weights and
completed cases' inputs and outputs. Missing outputs put the case back in
the queue. Detected changes stop the run for review.

The CSV has one row per case in input order. It includes the unique string
`case_id` (or the zero-based index), status, attempt count, cumulative case
time in seconds, errors, output paths, radiomics features and measurements the
model reports.
Nested results become columns such as `details.volume_ml`. Lists stay in JSON
cells. A resumed run can update its own unchanged CSV. Choose another filename
to keep an edited copy.

## Score masks against references

Compare a cohort of 3D NIfTI masks with reference masks, for example to test a model on your
own scans. Use the case list of the cohort run, its saved job and the reference file pattern.

```sh
medmlx cohort nnunet-liver --cases cases.json > job.json
medmlx evaluate --cases cases.json --job job.json --reference labels/{case}.nii.gz --output-dir scores
```

Give every case a `case_id`. It connects the case to its result and its reference file.

For masks you already have, list both files per case and leave out `--job`.

```sh
medmlx cases mask_path=masks/{case}.nii.gz reference_path=labels/{case}.nii.gz > pairs.json
medmlx evaluate --cases pairs.json --output-dir scores
```

In Python, `medmlx.evaluate_cohort` takes a list of cases and a new output
directory. For example, pair the masks from the [tumor comparison](#compare-two-scans-of-one-patient)
with reference masks on each scan's grid. Here both sets use 1 for liver and 2 for cancer.

```python
import medmlx

cases = [
    {
        "case_id": visit,
        "mask_path": f"tumor-change/{visit}_mask.nii.gz",
        "reference_path": f"labels/{visit}.nii.gz",
    }
    for visit in ("baseline", "followup")
]
report = medmlx.evaluate_cohort(cases, output_dir="tumor-scores")
print(report["evaluated"], report["failed"], report["summary_csv_path"])
```

For a cohort started in Python, save `result = cohort.wait()`. Use the
original case list and the completed job in
`medmlx.evaluate_cohort(cases, "scores", job=result.job, reference="labels/{case}.nii.gz")`.
The MCP tool `evaluate_cohort` takes `job_id` in place of `job`, along with
`cases`, `reference` and `output_dir`.

By default, equal label values are compared. When the reference numbers its labels
differently, or one mask splits what the other combines, describe each structure in a file
and pass it as `--labels`.

```json
[
  {"name": "liver", "prediction": [1, 2], "reference": [1]},
  {"name": "tumor", "prediction": [2], "reference": [3]}
]
```

| Score | Meaning |
| --- | --- |
| `dice`, `precision`, `sensitivity` | Voxel overlap, from 0 to 1. |
| `hd95_mm` | 95th percentile Hausdorff distance, the larger of both directions. |
| `mean_surface_distance_mm` | Mean distance over the surface voxels of both masks. |
| `surface_dice` | Share of surface voxels within `--tolerance-mm` (2 by default) of the other surface. |
| `volume_difference_ml`, `volume_difference_percent` | Mask minus reference. |

- `summary.csv` gives the mean, standard deviation, median, quartiles and range of each
  score per structure. `cases.csv` has one row per case and structure. `evaluation.json`
  holds both with the file paths.
- A structure in only one of the two masks is `missed` or `false_positive`. Its Dice is 0
  and it has no surface distance, so read the distances together with these counts. A
  structure in neither mask is `absent` and left out of the averages.
- Both masks need the same grid. Nothing is resampled, and a case with different grids is
  listed in `failed`. The command exits with code 1 if a case failed.
- Distances use the centers of surface voxels. Other tools can place the surface at the voxel
  edge and give slightly different values.

## Review segmentation masks

With the `all` extra, check a cohort of 3D NIfTI masks against their source
images. Save the completed cohort job and reuse the same case list.

```sh
medmlx cohort nnunet-liver --cases cases.json > job.json
medmlx qc-cohort --cases cases.json --job job.json --output-dir review
```

In Python, use `medmlx.qc_cohort(cases, "review", job=result.job)`. In MCP, pass
`qc_cohort` the completed `job_id` and the original `cases` from `run_cohort`.
Keep the order, the case IDs and the `--root` of the run. Mask paths and label
names come from the job. Use `role` for an output other than `mask` and `channel`
to select the source scan for `image_paths`, such as `flair`.

For existing masks, supply the source and mask paths directly. Compare
cases with the same acquisition protocol and label definitions. These are the
MCP `qc_cohort` arguments; with the CLI, save the `cases` array for `--cases`
and the `rules` array for `--rules`.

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

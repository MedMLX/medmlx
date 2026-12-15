<div align="center">

# MedMLX

Run medical imaging models on Apple Silicon with one Python API, command line or MCP server.

<a href="https://medmlx.org/models/siam/"><img src="https://raw.githubusercontent.com/MedMLX/medmlx/main/docs/models/siam.png" width="25%" alt="SIAM"></a><a href="https://medmlx.org/models/totalsegmentator-mlx/"><img src="https://raw.githubusercontent.com/MedMLX/medmlx/main/docs/models/totalsegmentator-mlx.png" width="25%" alt="TotalSegmentator"></a><a href="https://medmlx.org/models/mlxradiomics/"><img src="https://raw.githubusercontent.com/MedMLX/medmlx/main/docs/models/mlxradiomics.png" width="25%" alt="Radiomics"></a><a href="https://medmlx.org/models/synthseg-mlx/"><img src="https://raw.githubusercontent.com/MedMLX/medmlx/main/docs/models/synthseg-mlx.png" width="25%" alt="SynthSeg"></a>

[Browse models](https://medmlx.org/models/) · [Get started](https://medmlx.org/get-started/) · [MCP guide](https://medmlx.org/mcp/) · [Paper](https://www.medrxiv.org/content/10.64898/2026.10.28.26366762v1)

**Apple Silicon · Metal · Python 3.13** · [uv](https://docs.astral.sh/uv/)

</div>

<!-- mcp-name: org.medmlx/medmlx -->

## Install

```sh
uv tool install --python 3.13 --with "medmlx-core>=0.3.6,<0.3.7" "medmlx[all,mcp]"
```

The `all` and `segment` extras include SegResNet 0.6.1. Use `medmlx-core` 0.3.6 with these extras.
For a Python project, use `uv add "medmlx[all,mcp]" "medmlx-core>=0.3.6,<0.3.7"`.
Model weights download on first use and keep their own terms. For a smaller install,
replace `all` with one group.

| Extra | Installs |
| :--- | :--- |
| `all` | All bundled runtimes (`segment`, `generate`, `vision`, `dicom` and `reason-tools`) |
| `segment` | Segmentation runtimes, including SAM 3 video |
| `generate` | Reason-CT, NV-Generate, LesionDiffusion and FDG PET synthesis |
| `vision` | Lung nodule detection, RadImageNet features and radiomics |
| `dicom` | SimpleITK, pydicom and NiBabel for DICOM discovery, NIfTI conversion and grid checks |
| `mcp` | The MCP server |

`medmlx[all]` does not include `med-vlm-mlx` (`medgemma` and `medgemma-2`). Install `med-vlm-mlx` separately with `medmlx[mcp]` and local weights; see the [MedGemma guide](https://github.com/MedMLX/medmlx/blob/main/docs/medvlm-bridge.md).

## Quickstart

`medmlx models` lists the installed models. To segment a sample abdominal CT,
download it to a working folder and run from there:

```sh
mkdir -p ~/medmlx-work && cd ~/medmlx-work
curl -L -o ct.nii.gz https://raw.githubusercontent.com/wasserth/TotalSegmentator/d89e47f73d24f5fba732a715aeb6fdc0ae34526b/tests/reference_files/example_ct_sm.nii.gz
```

Then show the model's arguments, check that it can run, and run it:

```sh
medmlx describe mlx-segment-ct
medmlx check mlx-segment-ct image_path=ct.nii.gz output_dir=segment-ct
medmlx run mlx-segment-ct image_path=ct.nii.gz output_dir=segment-ct
```

- `KEY=VALUE` pairs take the argument names `describe` lists. Values are converted to the
  declared types; give lists and other JSON values as `KEY:=JSON`, for example
  `points:='[[120, 140, 60]]'`. `--arguments FILE` reads them from a JSON file.
- Relative paths resolve against the current folder, or against `--root`.
- `check` verifies Metal, arguments and input paths. A known blocker returns exit code 1.
- The first run downloads the `MedMLX/vista3d-ct-mlx` weights; later runs reuse the
  cache.
- The mask is written to `segment-ct/mask.nii.gz`.
- `medmlx setup --all --progress` pre-downloads automatic weights for installed models.
  Weight-free models (`fdg-pet-ct`, `mlxradiomics`) need no downloads; models with manual
  weights (`mrsegmentator`, `medgemma`, `medgemma-2`) are reported as unsupported and take
  a local `weights_path`. See
  [automatic weights and readiness](https://github.com/MedMLX/medmlx/blob/main/docs/setup.md).

### Segment organs and extract radiomics

The `segment-radiomics` workflow requires a source checkout. From the folder containing
`ct.nii.gz`, a CT in Hounsfield units, run the following commands.

```sh
git clone --depth 1 --branch main https://github.com/MedMLX/medmlx.git
uv run --project medmlx --locked --no-dev --extra segment --extra vision \
  medmlx run segment-radiomics image_path=ct.nii.gz structure=liver output_dir=liver-radiomics
```

The output directory contains the mask on the CT grid, a feature CSV and a JSON report.
For one row per organ, replace `structure=liver` with `'structure:=["liver","spleen"]'`.
The case ID defaults to the filename stem. Set `case_id=case01` to override it or
`params_path=settings.yaml` to select features and extraction settings.

### Train nnU-Net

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

## Models

<img src="https://raw.githubusercontent.com/MedMLX/medmlx/main/docs/gallery.jpg" alt="Outputs across CT, simulated FDG PET, radiographs, endoscopy and MRI" width="100%">

[Image credits](https://medmlx.org/assets/hero/credits.html)

Find installed segmentation models that accept CT, declare a liver label and
support cohorts. Use the returned IDs with `medmlx describe` and `medmlx run`.

```sh
medmlx models --task segmentation --modality CT --output-label liver --cohort
```

In Python, call `medmlx.list_models(task="segmentation", modality="CT", output_label="liver", cohort=True)`.
The `query` filter searches model names, IDs, packages, tasks, summaries and
declared output labels. Use `output_label` for a complete label name. Word order,
case and separators are ignored, so `left kidney` matches `kidney_left` and
excludes `kidney_cyst_left`. The `matched_labels` map gives label values and
names. It is empty for a text-only match. Models that determine labels from
prompts or local weights may have no declared labels.

`--modality CT` includes models that also need other scans. To narrow the
search to the scans on hand, pass one description per image. For example,
find renal models for a single arterial CT in Hounsfield units (HU).

```sh
medmlx models --query renal --available-inputs \
  '[{"modality":"CT","contrast":"enhanced","phase":"arterial","units":"HU"}]'
```

UNesT accepts one arterial or portal venous CT. Renal SegResNet needs arterial,
venous and excretory CT together. Each `input_requirements` entry describes one
alternative. All its images are required. Input filters skip models without
declared requirements.

With the `dicom` extra, [match scans in a DICOM folder](docs/mcp.md#match-a-dicom-folder)
by study. This reads headers and suggests inputs without converting files.

```sh
medmlx models --dicom-dir scans --query renal
```

In Python, use `medmlx.list_models(dicom_series=medmlx.list_dicom_series("scans"), query="renal")`.
Review the proposed series, then use `medmlx describe` for the full requirements
and `medmlx check` to check the arguments and converted files.

For [a folder of studies](docs/mcp.md#prepare-a-dicom-cohort), check which
studies have all three renal CT phases on the same grid. Review the report
before converting eligible studies into a new directory.

```sh
medmlx discover-cohort segresnet-renal-cect studies
medmlx prepare-cohort segresnet-renal-cect studies prepared
```

Python and MCP expose `discover_cohort` and `prepare_cohort`. Preparation writes
NIfTI files and a list of run arguments. Inference is a separate step.

| Model ID | Task | Input | Install |
| :--- | :--- | :--- | :--- |
| `musclemap` | 113 muscle and bone structures | MRI, CT | segment |
| `totalsegmentator` | Whole-body CT segmentation | CT | segment |
| `mlx-segment-ct`, `mlx-segment-ctmr` | Automatic and point-prompted segmentation (VISTA-3D) | CT, MRI | segment |
| `nnunet-liver`, `nnunet-pancreas`, `nnunet-autopet`, `nnunet-brats2021` | Organ and tumor segmentation (nnU-Net v2) | CT, PET/CT, brain MRI | segment |
| `nnunet-hepaticvessel` | Hepatic vessels and liver tumors | Portal venous CT | [nnunet-mlx (dev)](https://github.com/MedMLX/nnunet-mlx/tree/dev) |
| `nnunet-veela` | Liver, hepatic veins and portal veins | Portal venous CT | [nnunet-mlx (dev)](https://github.com/MedMLX/nnunet-mlx/tree/dev) |
| `nnunet-atlas2023-liver` | Liver and tumor in hepatocellular carcinoma | Contrast-enhanced T1 MRI | [nnunet-mlx (dev)](https://github.com/MedMLX/nnunet-mlx/tree/dev) |
| `mrsegmentator` | Multi-organ MRI segmentation | MRI | segment |
| `siam` | Whole-head segmentation from any MRI contrast or CT | Head MRI, CT | segment |
| `siam-v4` | Whole-head tissue cascade (1 mm → 0.5 mm) and sub-region parcellation (SIAM v0.4) | Head MRI, CT | [nnunet-mlx (dev)](https://github.com/MedMLX/nnunet-mlx/tree/dev) |
| `synthseg` | Brain segmentation and parcellation | Brain MRI, CT | segment |
| `medsam2` | Box-, point- or mask-prompted masks with propagation | NIfTI slices or volumes, frames | segment |
| `sam3` | Text-, box- or point-prompted image segmentation | 2D images, video frames | segment |
| `biomedparse-v2` | Text-prompted segmentation | 3D volumes, 2D images | segment |
| `swin-unetr` | 13 abdominal organs | Contrast CT | segment |
| `segresnet-renal-cect` | Renal arteries, veins, ureters, tumors and parenchyma | Arterial, venous and excretory CT | segment |
| `unest` | Kidney cortex, medulla and collecting system | Arterial or portal venous CT | segment |
| `flexray` | Radiograph anatomy | Radiographs | segment |
| `flexible-unet` | Surgical tools | Endoscopy frames | segment |
| `lung-nodule` | Lung nodule detection | Chest CT | vision |
| `merlin` | CT embeddings, spatial feature maps and phenotype probabilities | CT | [merlin-mlx](https://github.com/MedMLX/merlin-mlx#install) |
| `merlin-five-year` | Five-year risk estimates for six chronic diseases | CT | [merlin-mlx](https://github.com/MedMLX/merlin-mlx#install) |
| `merlin-text` | Text embeddings and similarity between a CT and a report | Report text, optional CT features | [merlin-mlx](https://github.com/MedMLX/merlin-mlx#install) |
| `merlin-report` | Draft findings for 13 organ systems | Abdominal CT | [merlin-mlx](https://github.com/MedMLX/merlin-mlx#install) |
| `radimagenet-*` | Radiology image features | 2D images | vision |
| `segment-radiomics` | Extract radiomics for one or more segmented organs | CT | [From source](#segment-organs-and-extract-radiomics) |
| `mlxradiomics` | Radiomics features and voxel maps | Image and label mask | vision |
| `mlx-reason-ct` | CT reports and question answering | CT | generate |
| `reason-ct-tools` | Reason-CT with nodule detection and MedSAM2 masks | Chest CT | reason-tools |
| `mlx-generate-ctmr-ct`, `-mr`, `-mr-brain` | Synthetic CT and MRI | Label maps or anatomy | generate |
| `lesiondiffusion` | Synthetic CT lesions | CT and organ mask | generate |
| `fdg-pet-ct` | Synthetic FDG PET (weight-free) | CT and labels | generate |
| `medgemma-2` | MedGemma 2 E4B and 26B-A4B image-to-text | 2D images | [med-vlm-mlx](https://github.com/MedMLX/medmlx/blob/main/docs/medvlm-bridge.md#medgemma-2) |
| `medgemma` | MedGemma 1 and 1.5 image-to-text | 2D images | [med-vlm-mlx](https://github.com/MedMLX/medmlx/blob/main/docs/medvlm-bridge.md) |

Each model has its own repository in the [MedMLX organization](https://github.com/MedMLX).
`medgemma`, `medgemma-2` and `mrsegmentator` require local weights.

### Memory

MedMLX runs one model at a time by default. Readiness compares the declared peak
with available memory. The table follows the locked source checkout. The PyPI
install above uses SegResNet 0.6.1, which declares 4.1 GB.

<!-- memory-table:start -->
| Model | Peak MLX memory |
| :--- | ---: |
| `siam` | 16.0 GB |
| `nnunet-pancreas` | 14.5 GB |
| `mlx-reason-ct` | 12.5 GB |
| `mlx-generate-ctmr-ct`, `synthseg` | 11.6 GB |
| `mlx-segment-ctmr` | 11.0 GB |
| `mlx-generate-ctmr-mr`, `mlx-generate-ctmr-mr-brain` | 8.7 GB |
| `nnunet-brats2021` | 7.5 GB |
| `unest` | 7.3 GB |
| `swin-unetr` | 6.4 GB |
| `lung-nodule`, `mlx-segment-ct` | 6.0 GB |
| `nnunet-liver` | 5.6 GB |
| `sam3` | 5.4 GB |
| `lesiondiffusion` | 5.2 GB |
| `totalsegmentator` | 5.0 GB |
| `nnunet-autopet` | 4.8 GB |
| `biomedparse-v2` | 3.9 GB |
| `segresnet-renal-cect` | 2.9 GB |
| `fdg-pet-ct` | 2.8 GB |
| `musclemap` | 2.4 GB |
| `medsam2` | 1.3 GB |
| `flexray` | 1.2 GB |
| `radimagenet-inceptionresnetv2` | 0.5 GB |
| `flexible-unet` | 0.3 GB |
| `mlxradiomics`, `radimagenet-densenet121`, `radimagenet-inceptionv3`, `radimagenet-resnet50` | 0.2 GB |

Models without a declared peak (`mrsegmentator`, `nnunet`, `reason-ct-tools`, `segment-radiomics`) record their measured peak after each run, and `medmlx describe` reports it.
<!-- memory-table:end -->

#### Development models

| Model | Measured on | Peak MLX memory |
| :--- | :--- | ---: |
| `siam-v4` | 192×192×160 T1 MRI with the 0.5 mm `Head` pass | 13.6 GB |
| `nnunet-veela` | 512×512×46 portal venous CT | 3.35 GB |
| `nnunet-hepaticvessel` | 512×512×46 portal venous CT | 3.31 GB |
| `nnunet-atlas2023-liver` | 320×260×72 contrast-enhanced T1 MRI | 3.16 GB |

#### Separately installed models

With `merlin-mlx` 0.2.0, `merlin-report` declares 16.0 GB, `merlin` and `merlin-five-year`
declare 1.9 GB each, and `merlin-text` declares 0.7 GB.

Installing `med-vlm-mlx>=0.5.0` registers `medgemma` (4.5 GB declared peak for MedGemma 1.5 4B; 18.0 GB for 27B) and `medgemma-2` (6.6 GB declared peak for E4B; 16.9 GB for 26B-A4B) through MedMLX's native model registry.

## MCP

`medmlx serve --root /path/to/work` runs a stdio MCP server that lets an
assistant list models, check inputs and run jobs. `--root` sets the working
directory for relative paths and is not a filesystem boundary; add
`--restrict-root` to reject path arguments outside that folder. For Claude Code:

```sh
mkdir -p ~/medmlx-work
claude mcp add --scope user medmlx -- "$(uv tool dir --bin --color never)/medmlx" serve --root "$HOME/medmlx-work"
```

For clients configured with JSON, use absolute paths:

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

Disconnecting the client cancels its running jobs. The
[MCP guide](https://github.com/MedMLX/medmlx/blob/main/docs/mcp.md) covers Codex,
other clients, tools and a complete job workflow.

## Python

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
```

`result.job` holds the full job record, including `log_tail`.

For cases that arrive individually, open a session and submit each case to the
same worker. The loader runs once and the worker releases its weights on exit.

```python
import medmlx

with medmlx.open_session("flexible-unet") as model:
    for frame, destination in incoming_frames:
        case = model.submit(image_path=frame, output_dir=destination)
        print(case.outputs if case.ok else case.error)
```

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
time in seconds, errors, output paths and measurements the model reports.
Nested results become columns such as `details.volume_ml`. Lists stay in JSON
cells. A resumed run can update its own unchanged CSV. Choose another filename
to keep an edited copy.

### Review segmentation masks

With the `all` extra, [check a cohort of 3D NIfTI masks](docs/mcp.md#review-segmentation-masks)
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

## More

- [Reason-CT with nodule tools](https://github.com/MedMLX/medmlx/blob/main/docs/reason-ct-tools.md):
  detect and segment nodules, then browse masks and measurements in a local CT viewer.
- [MedGemma (`med-vlm-mlx`)](https://github.com/MedMLX/medmlx/blob/main/docs/medvlm-bridge.md):
  install `med-vlm-mlx` alongside MedMLX to run MedGemma 1, 1.5, and 2 natively with local weights.
- Development: [declaring models](https://github.com/MedMLX/medmlx/blob/main/docs/declaring-models.md),
  [checkpoint conversion](https://github.com/MedMLX/medmlx/blob/main/conversion/README.md)
  and the [shared core runtime](https://github.com/MedMLX/medmlx/blob/main/packages/core/docs/technical.md).

## Citation

Sandoval J, Sandoval A Jr, Saleem A. MedMLX: On-Device Medical Imaging AI for Apple Silicon. *medRxiv*. 2026. [doi:10.64898/2026.10.28.26366762](https://www.medrxiv.org/content/10.64898/2026.10.28.26366762v1)

```bibtex
@article{sandoval2026medmlx,
  title   = {MedMLX: On-Device Medical Imaging AI for Apple Silicon},
  author  = {Sandoval, Joseph and Sandoval, Jr., Alfredo and Saleem, Arsalan},
  journal = {medRxiv},
  year    = {2026},
  doi     = {10.64898/2026.10.28.26366762},
  url     = {https://www.medrxiv.org/content/10.64898/2026.10.28.26366762v1}
}
```

## License

[Apache-2.0](https://github.com/MedMLX/medmlx/blob/main/LICENSE). See [third-party notices](https://github.com/MedMLX/medmlx/blob/main/THIRD_PARTY_NOTICES.md).
Runtimes and model weights retain their own terms.
MedMLX is research software and is not a medical device; model outputs require human review.

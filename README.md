<div align="center">

# MedMLX

One Python API, command line and MCP server for native medical imaging on Apple Silicon.
Run TotalSegmentator, nnU-Net, MedSAM2, SynthSeg and more through their independent MLX runtimes.

[![PyPI](https://img.shields.io/pypi/v/medmlx)](https://pypi.org/project/medmlx/)
[![Python](https://img.shields.io/badge/python-3.13-blue)](https://pypi.org/project/medmlx/)
[![Downloads](https://raw.githubusercontent.com/MedMLX/.github/badges/medmlx.svg)](https://github.com/MedMLX/.github/blob/badges/README.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue)](https://github.com/MedMLX/medmlx/blob/main/LICENSE)
[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-MLX-black?logo=apple)](https://github.com/ml-explore/mlx)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-weights-yellow)](https://huggingface.co/MedMLX)
[![MCP](https://img.shields.io/badge/MCP-server-A51C30)](https://github.com/MedMLX/medmlx/blob/main/docs/mcp.md)

[Models](#models) · [Setup guide](https://github.com/MedMLX/medmlx/blob/main/docs/setup.md) · [MCP guide](https://github.com/MedMLX/medmlx/blob/main/docs/mcp.md) · [Website](https://medmlx.org) · [Paper](https://www.medrxiv.org/content/10.64898/2026.10.28.26366762v1)

<img src="https://raw.githubusercontent.com/MedMLX/medmlx/main/docs/gallery.jpg" alt="Outputs across CT, PET/CT, radiographs, endoscopy and MRI" width="100%">

**Apple Silicon · Metal · Python 3.13** · [uv](https://docs.astral.sh/uv/)

</div>

## Install

```sh
uv tool install --python 3.13 "medmlx[all,mcp]"
```

For a Python project, use `uv add "medmlx[all,mcp]"`. Run `uv tool upgrade medmlx` to
update MedMLX and its models. Model weights download on first use and keep their own
terms. For a smaller install, replace `all` with one group:

| Extra | Installs |
| :--- | :--- |
| `all` | Every model runtime, with Reason-CT tools |
| `segment` | Segmentation runtimes, including SAM 3 video |
| `generate` | Reason-CT, NV-Generate, LesionDiffusion and FDG PET synthesis |
| `vision` | Lung nodule detection, RadImageNet features and radiomics |
| `mcp` | The MCP server |

## Quickstart

`medmlx models` lists the installed models. To segment a CT scan, put it in a
working folder and run from there:

```sh
mkdir -p ~/medmlx-work && cd ~/medmlx-work
cp /path/to/ct.nii.gz .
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
- `check` checks Metal, the arguments and the input paths without downloading anything.
- The first run downloads the `MedMLX/vista3d-ct-mlx` weights; later runs reuse the
  cache.
- The mask is written to `segment-ct/mask.nii.gz`.
- `medmlx setup --all --progress` downloads every model's weights for offline use. See
  [automatic weights and readiness](https://github.com/MedMLX/medmlx/blob/main/docs/setup.md).

## Models

Model IDs are what `medmlx run` and `medmlx describe` take.

| Model ID | Task | Input | Extra |
| :--- | :--- | :--- | :--- |
| `musclemap` | 113 muscle and bone structures | MRI, CT | segment |
| `totalsegmentator` | Whole-body CT segmentation | CT | segment |
| `mlx-segment-ct`, `mlx-segment-ctmr` | Automatic and point-prompted segmentation (VISTA-3D) | CT, MRI | segment |
| `nnunet-liver`, `nnunet-pancreas`, `nnunet-autopet`, `nnunet-brats2021` | Organ and tumor segmentation (nnU-Net v2) | CT, PET/CT, brain MRI | segment |
| `mrsegmentator` | Multi-organ MRI segmentation | MRI | segment |
| `siam` | Whole-head segmentation from any MRI contrast or CT | Head MRI, CT | segment |
| `siam-v4` | Whole-head tissue cascade (1 mm → 0.5 mm) and sub-region parcellation (SIAM v0.4) | Head MRI, CT | segment |
| `synthseg` | Brain segmentation and parcellation | Brain MRI, CT | segment |
| `medsam2` | Box-, point- or mask-prompted masks with propagation | NIfTI slices or volumes, frames | segment |
| `sam3` | Text-, box- or point-prompted image segmentation | 2D images, video frames | segment |
| `biomedparse-v2` | Text-prompted segmentation | 3D volumes, 2D images | segment |
| `swin-unetr` | 13 abdominal organs | Contrast CT | segment |
| `segresnet-renal-cect` | Renal arteries, veins, ureters, tumors and parenchyma | Multiphase CT | segment |
| `unest` | Kidney cortex, medulla and collecting system | CT | segment |
| `flexray` | Radiograph anatomy | Radiographs | segment |
| `flexible-unet` | Surgical tools | Endoscopy frames | segment |
| `lung-nodule` | Lung nodule detection | Chest CT | vision |
| `radimagenet-*` | Radiology image features | 2D images | vision |
| `mlxradiomics` | Radiomics features and voxel maps | Image and label mask | vision |
| `mlx-reason-ct` | CT reports and question answering | CT | generate |
| `reason-ct-tools` | Reason-CT with nodule detection and MedSAM2 masks | Chest CT | reason-tools |
| `mlx-generate-ctmr-ct`, `-mr`, `-mr-brain` | Synthetic CT and MRI | Label maps or anatomy | generate |
| `lesiondiffusion` | Synthetic CT lesions | CT and organ mask | generate |
| `fdg-pet-ct` | Synthetic FDG PET (weight-free) | CT and labels | generate |
| `medgemma-2` | MedGemma 2 E4B and 26B-A4B image-to-text | 2D images | [bridge](docs/medvlm-bridge.md#medgemma-2) |
| `medgemma` | Image-to-text through a separate environment | 2D images | [bridge](https://github.com/MedMLX/medmlx/blob/main/docs/medvlm-bridge.md) |

Each model has its own repository in the [MedMLX organization](https://github.com/MedMLX).
`medgemma`, `medgemma-2` and `mrsegmentator` require local weights.

### Memory

MedMLX runs one model at a time by default. It never refuses a run for memory:
readiness reports a model's peak next to the memory available, and the run starts
either way, so a Mac with too little memory may swap or fail. Declared peaks:

<!-- memory-table:start -->
| Model | Peak MLX memory |
| :--- | ---: |
| `siam` | 16.0 GB |
| `nnunet-pancreas` | 14.5 GB |
| `siam-v4` | 13.6 GB |
| `mlx-reason-ct` | 12.5 GB |
| `synthseg` | 11.6 GB |
| `mlx-generate-ctmr-ct` | 11.1 GB |
| `mlx-segment-ctmr` | 11.0 GB |
| `mlx-generate-ctmr-mr`, `mlx-generate-ctmr-mr-brain` | 10.2 GB |
| `nnunet-brats2021`, `swin-unetr` | 7.5 GB |
| `unest` | 7.3 GB |
| `lung-nodule`, `mlx-segment-ct` | 6.0 GB |
| `nnunet-liver` | 5.6 GB |
| `sam3` | 5.4 GB |
| `lesiondiffusion` | 5.2 GB |
| `totalsegmentator` | 5.0 GB |
| `nnunet-autopet` | 4.8 GB |
| `segresnet-renal-cect` | 4.1 GB |
| `biomedparse-v2` | 3.9 GB |
| `fdg-pet-ct` | 2.8 GB |
| `medsam2` | 1.3 GB |
| `flexray` | 1.2 GB |
| `radimagenet-inceptionresnetv2` | 0.5 GB |
| `flexible-unet` | 0.3 GB |
| `mlxradiomics`, `radimagenet-densenet121`, `radimagenet-inceptionv3`, `radimagenet-resnet50` | 0.2 GB |

Models without a declared peak (`medgemma`, `mrsegmentator`, `reason-ct-tools`) record their measured peak after each run, and `medmlx describe` reports it.
<!-- memory-table:end -->

`medgemma` runs in its own interpreter, outside this check. Describing a chest
radiograph peaks at 4.4 GB with MedGemma 1.5 4B and 17.9 GB with MedGemma 27B.

## MCP

`medmlx serve --root /path/to/work` runs a stdio MCP server that lets an
assistant list models, check inputs and run jobs in that folder. For Claude Code:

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

For a model whose package exports `load_model`, queue up to 256 cases with one
loaded model:

```python
with medmlx.start_cohort(
    "nnunet-liver",
    preparation={"weights_path": "liver-model"},
    cases=[
        {"image_path": "ct-a.nii.gz", "output_dir": "out-a"},
        {"image_path": "ct-b.nii.gz", "output_dir": "out-b"},
    ],
) as cohort:
    for case in cohort.wait().cases:
        print(case.index, case.outputs if case.ok else case.error)
```

Cases run in order and report individual results or errors. Weights and model
configuration stay fixed until the cohort closes automatically after its final
case. Leaving the context early cancels the worker and its child processes.

## More

- [Reason-CT with nodule tools](https://github.com/MedMLX/medmlx/blob/main/docs/reason-ct-tools.md):
  detect and segment nodules, then browse masks and measurements in a local CT viewer.
- [MedGemma bridge](https://github.com/MedMLX/medmlx/blob/main/docs/medvlm-bridge.md):
  run MedGemma in a managed environment with local weights.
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

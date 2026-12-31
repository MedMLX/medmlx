<div align="center">

# MedMLX

Run medical imaging models on Apple Silicon with Python, the command line or an MCP client.

<a href="https://medmlx.org/models/siam/"><img src="https://raw.githubusercontent.com/MedMLX/medmlx/main/docs/models/siam.png" width="25%" alt="SIAM"></a><a href="https://medmlx.org/models/totalsegmentator-mlx/"><img src="https://raw.githubusercontent.com/MedMLX/medmlx/main/docs/models/totalsegmentator-mlx.png" width="25%" alt="TotalSegmentator"></a><a href="https://medmlx.org/models/mlxradiomics/"><img src="https://raw.githubusercontent.com/MedMLX/medmlx/main/docs/models/mlxradiomics.png" width="25%" alt="Radiomics"></a><a href="https://medmlx.org/models/synthseg-mlx/"><img src="https://raw.githubusercontent.com/MedMLX/medmlx/main/docs/models/synthseg-mlx.png" width="25%" alt="SynthSeg"></a>

[Browse models](https://medmlx.org/models/) · [Workflows](https://medmlx.org/workflows/) · [Get started](https://medmlx.org/get-started/) · [Python API](https://medmlx.org/python/) · [MCP guide](https://medmlx.org/mcp/) · [Weights](https://huggingface.co/MedMLX) · [Paper](https://www.medrxiv.org/content/10.64898/2026.10.28.26366762v1)

</div>

<!-- mcp-name: org.medmlx/medmlx -->

| Task | Model or workflow |
| :--- | :--- |
| Segment 117 anatomical structures on CT | [TotalSegmentator](https://github.com/MedMLX/totalsegmentator-mlx) · `totalsegmentator` |
| Export liver volumes from a CT cohort to CSV | [Measure organ volumes](https://github.com/MedMLX/medmlx/blob/main/docs/workflows.md#measure-organ-and-lesion-volumes) · `measure` with `preset=liver` |
| Extract radiomic features and generate voxel maps | [MLX Radiomics](https://github.com/MedMLX/mlx-radiomics) · `mlxradiomics` |
| Label brain regions on MRI or CT (3D NIfTI) | [SynthSeg](https://github.com/MedMLX/synthseg-mlx) · `synthseg` |
| Segment head tissues on MRI or CT | [SIAM v4](https://github.com/MedMLX/nnunet-mlx/blob/main/docs/technical.md#siam-v4) · `siam-v4` |
| Detect and measure lung nodules on chest CT | [Reason-CT tools](https://github.com/MedMLX/medmlx/blob/main/docs/reason-ct-tools.md) · `reason-ct-tools` |
| Ask questions about medical images | [MedGemma 2](https://github.com/MedMLX/medmlx/blob/main/docs/medvlm-bridge.md) · `medgemma-2` |

[Full catalog with inputs and peak memory](https://github.com/MedMLX/medmlx/blob/main/docs/models.md) · Run `medmlx models` to see what’s installed.

## Install

Use [uv](https://docs.astral.sh/uv/) to install MedMLX with Python 3.13 or 3.14. Inference runs on Metal.

```sh
uv tool install --python 3.13 "medmlx[all,mcp]"
```

Try it on a sample CT:

```sh
medmlx demo
```

The first run downloads a small public CT and 66 MB of TotalSegmentator weights.
It lists the organ volumes and saves a preview image to `medmlx-demo/preview.png`.

<details>
<summary><a name="segment-a-sample-ct"></a>Segment a sample abdominal CT</summary>

Download the sample CT, check the inputs and segment it with VISTA-3D:

```sh
work=$(mktemp -d "$HOME/medmlx-work.XXXXXX") && cd "$work" && pwd &&
curl -fL -o ct.nii.gz https://raw.githubusercontent.com/wasserth/TotalSegmentator/d89e47f73d24f5fba732a715aeb6fdc0ae34526b/tests/reference_files/example_ct_sm.nii.gz &&
medmlx describe mlx-segment-ct
medmlx check mlx-segment-ct image_path=ct.nii.gz output_dir=segment-ct
medmlx run mlx-segment-ct image_path=ct.nii.gz output_dir=segment-ct
```

The first run downloads the `MedMLX/vista3d-ct-mlx` weights and writes the mask to
`segment-ct/mask.nii.gz`. Later runs reuse the cached weights.

</details>

<details>
<summary><a name="python"></a>Run the sample CT in Python</summary>

Run `uv add "medmlx[all,mcp]"` in your project. Set `root` to the folder printed by the sample CT command.

```python
import medmlx

result = medmlx.run(
    "mlx-segment-ct",
    image_path="ct.nii.gz",
    output_dir="segment-ct-python",
    root="/path/to/medmlx-work",
)
print(result.outputs["mask"])
```

</details>

## Use with an agent

Use the MedMLX MCP server to segment a CT with [TotalSegmentator](https://medmlx.org/models/totalsegmentator-mlx/) or label brain regions on MRI with [SynthSeg](https://medmlx.org/models/synthseg-mlx/).

Connect [Codex](https://github.com/MedMLX/medmlx/blob/main/docs/mcp.md#codex), [Claude Code](https://github.com/MedMLX/medmlx/blob/main/docs/mcp.md#claude-code) or [another MCP client](https://github.com/MedMLX/medmlx/blob/main/docs/mcp.md#json-configured-clients) to list models, check inputs and run jobs.
Set the server command to `medmlx serve --root /path/to/work`. Add
`--restrict-root` to reject path arguments outside that folder.

To [measure a local mask](https://github.com/MedMLX/medmlx/blob/main/docs/mcp.md#run-a-model) without running segmentation, use a 3D NIfTI mask with integer labels and a new output directory. Call `check_run` with the following arguments.

```json
{"model_id":"measure","arguments":{"mask_path":"mask.nii.gz","output_dir":"measurements"}}
```

When `run_ready` is `true`, call `run_model` with the same arguments. Pass its `job_id` to `get_job` as `{"job_id":"<returned ID>"}`. Repeat while `state` is `running`.

On `completed`, read `result.outputs.measurements_table` (`measurements/measurements.csv` here). On `failed` or `cancelled`, stop and inspect the job details.

For Claude Desktop, open [medmlx.mcpb](https://github.com/MedMLX/medmlx/releases/latest/download/medmlx.mcpb) and choose a folder for scans and results.

The optional [MedMLX skill](https://github.com/MedMLX/medmlx/blob/main/skills/medmlx/SKILL.md) helps your agent choose a model and run it through MCP or the CLI. The Claude Code plugin already includes it. With Node.js installed, add the skill separately with

```sh
npx skills add MedMLX/medmlx --skill medmlx
```

## Guides

- [Weights and setup](https://github.com/MedMLX/medmlx/blob/main/docs/setup.md) · Download weights in advance with `medmlx setup --all --progress`.
- [Workflows](https://github.com/MedMLX/medmlx/blob/main/docs/workflows.md) · Extract radiomics, train nnU-Net, prepare DICOM studies or review masks.

To export liver volumes from 3D NIfTI CT scans in Hounsfield units, prepare a [case list](https://github.com/MedMLX/medmlx/blob/main/docs/workflows.md#run-a-cohort-with-medmlx-cohort) with a new output directory for each scan. Save `{"preset":"liver"}` in `liver.json`.

```sh
medmlx cohort measure --cases cases.json --preparation liver.json --csv volumes.csv
```

Check `status` for each case in `volumes.csv`. The `details.summary.liver_volume_ml` column gives the liver volume in milliliters.

## Citation and license

Sandoval J, Sandoval A Jr, Saleem A. MedMLX: On-Device Medical Imaging AI for Apple Silicon. *medRxiv*. 2026. [doi:10.64898/2026.10.28.26366762](https://www.medrxiv.org/content/10.64898/2026.10.28.26366762v1) · [Citation file](https://github.com/MedMLX/medmlx/blob/main/CITATION.cff)

[Apache-2.0](https://github.com/MedMLX/medmlx/blob/main/LICENSE). See [third-party notices](https://github.com/MedMLX/medmlx/blob/main/THIRD_PARTY_NOTICES.md).
Runtimes and model weights retain their own terms.
MedMLX is research software and is not a medical device. Model outputs require human review.

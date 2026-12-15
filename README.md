<div align="center">

# MedMLX

Run medical imaging models on Apple Silicon with Python, the command line or an MCP client.

<a href="https://medmlx.org/models/siam/"><img src="https://raw.githubusercontent.com/MedMLX/medmlx/main/docs/models/siam.png" width="25%" alt="SIAM"></a><a href="https://medmlx.org/models/totalsegmentator-mlx/"><img src="https://raw.githubusercontent.com/MedMLX/medmlx/main/docs/models/totalsegmentator-mlx.png" width="25%" alt="TotalSegmentator"></a><a href="https://medmlx.org/models/mlxradiomics/"><img src="https://raw.githubusercontent.com/MedMLX/medmlx/main/docs/models/mlxradiomics.png" width="25%" alt="Radiomics"></a><a href="https://medmlx.org/models/synthseg-mlx/"><img src="https://raw.githubusercontent.com/MedMLX/medmlx/main/docs/models/synthseg-mlx.png" width="25%" alt="SynthSeg"></a>

[Browse models](https://medmlx.org/models/) · [MCP guide](https://medmlx.org/mcp/) · [Python API](https://medmlx.org/python/) · [Paper](https://www.medrxiv.org/content/10.64898/2026.10.28.26366762v1)

</div>

<!-- mcp-name: org.medmlx/medmlx -->

## Install

Use [uv](https://docs.astral.sh/uv/) to install MedMLX with Python 3.13. Inference runs on Metal.

```sh
uv tool install --python 3.13 "medmlx[all,mcp]"
```

## Segment a sample CT

```sh
work=$(mktemp -d "$HOME/medmlx-work.XXXXXX") && cd "$work" && pwd &&
curl -fL -o ct.nii.gz https://raw.githubusercontent.com/wasserth/TotalSegmentator/d89e47f73d24f5fba732a715aeb6fdc0ae34526b/tests/reference_files/example_ct_sm.nii.gz &&
medmlx describe mlx-segment-ct
medmlx check mlx-segment-ct image_path=ct.nii.gz output_dir=segment-ct
medmlx run mlx-segment-ct image_path=ct.nii.gz output_dir=segment-ct
```

The first run downloads the `MedMLX/vista3d-ct-mlx` weights and writes the mask to
`segment-ct/mask.nii.gz`. Later runs reuse the cached weights.

## Use with an agent

Connect [Codex](https://github.com/MedMLX/medmlx/blob/main/docs/mcp.md#codex), [Claude Code](https://github.com/MedMLX/medmlx/blob/main/docs/mcp.md#claude-code) or [another MCP client](https://github.com/MedMLX/medmlx/blob/main/docs/mcp.md#json-configured-clients) to list models, check inputs and run jobs.
Set the server command to `medmlx serve --root /path/to/work`. Add
`--restrict-root` to reject path arguments outside that folder.

## Python

Run `uv add "medmlx[all,mcp]"` in your project. Set `root` to the folder printed above. If you ran the CLI example, change `output_dir` to `segment-ct-python`.

```python
import medmlx

result = medmlx.run(
    "mlx-segment-ct",
    image_path="ct.nii.gz",
    output_dir="segment-ct",
    root="/path/to/medmlx-work",
)
print(result.outputs["mask"])
```

## Guides

- [Models and memory](https://github.com/MedMLX/medmlx/blob/main/docs/models.md) · Run `medmlx models` to see what’s installed.
- [Weights and setup](https://github.com/MedMLX/medmlx/blob/main/docs/setup.md) · Download weights in advance with `medmlx setup --all --progress`.
- [Workflows](https://github.com/MedMLX/medmlx/blob/main/docs/workflows.md) · Extract radiomics, train nnU-Net, prepare DICOM studies or review masks.

## Citation and license

Sandoval J, Sandoval A Jr, Saleem A. MedMLX: On-Device Medical Imaging AI for Apple Silicon. *medRxiv*. 2026. [doi:10.64898/2026.10.28.26366762](https://www.medrxiv.org/content/10.64898/2026.10.28.26366762v1) · [Citation file](https://github.com/MedMLX/medmlx/blob/main/CITATION.cff)

[Apache-2.0](https://github.com/MedMLX/medmlx/blob/main/LICENSE). See [third-party notices](https://github.com/MedMLX/medmlx/blob/main/THIRD_PARTY_NOTICES.md).
Runtimes and model weights retain their own terms.
MedMLX is research software and is not a medical device. Model outputs require human review.

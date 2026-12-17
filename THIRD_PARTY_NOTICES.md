# Third-party notices

## Gallery image

The [gallery](https://huggingface.co/spaces/MedMLX/README/resolve/main/showcase/medmlx.jpg) uses [MedMLX catalog images](https://medmlx.org/assets/hero/credits.html). Each panel retains its source terms.

- MuscleMap and TotalSegmentator use [autoPET-III-Lite](https://huggingface.co/datasets/YongchengYAO/autoPET-III-Lite), CC BY-NC 4.0.
- SIAM uses the defaced [OpenNeuro ds000001](https://openneuro.org/datasets/ds000001) sub-01 T1 image, CC0, and [SIAM](https://zenodo.org/records/17733431) weights by Valabregue et al., CC BY 4.0.
- SwinUNETR, MLX Radiomics and VISTA-3D use [AMOS22](https://zenodo.org/records/7262581) by Yuanfeng Ji et al. The Zenodo record lists CC BY 4.0 and the archive lists CC BY-SA 4.0. These panels use CC BY-SA 4.0.
- SynthSeg shows cortical regions from the sub-01 T1 MRI in [OpenNeuro ds000001](https://openneuro.org/datasets/ds000001), CC0. The earlier `docs/gallery.jpg` shows labels on a synthetic T1 image from NVIDIA NV-Generate-MR-Brain.
- MedSAM2 uses [LUNA16](https://zenodo.org/records/3723295) by Bram van Ginneken and Colin Jacobs, CC BY 4.0. The underlying LIDC-IDRI images are CC BY 3.0.
- SegResNet uses [CPTAC-CCRCC](https://doi.org/10.7937/k9/tcia.2018.oblamn27) from the National Cancer Institute Clinical Proteomic Tumor Analysis Consortium, The Cancer Imaging Archive, CC BY 4.0.
- FleXray uses Mikael Häggström's [chest radiograph](https://commons.wikimedia.org/wiki/File:Normal_posteroanterior_(PA)_chest_radiograph_(X-ray).jpg), CC0 1.0.
- Simulated FDG PET overlays simulated uptake on a CT from [FDG-PET-CT-Lesions](https://doi.org/10.7937/gkr0-xv29), Gatidis and Kuestner (2022), version 2, The Cancer Imaging Archive, CC BY 4.0.
- FlexibleUNet uses [Kvasir-Instrument](https://datasets.simula.no/kvasir-instrument/) by Jha et al. for research and education. Commercial use requires permission.

The repository's Apache-2.0 license does not relicense these source materials.

MedMLX-authored API, CLI, MCP and tooling code is licensed under
[Apache-2.0](LICENSE). Upstream portions retain their own attribution and terms.

## MONAI-derived shared runtime

The shared runtime in `packages/core` contains sliding-window algorithms derived
from MONAI 1.6.0 and channel-last layer arithmetic translated from MONAI 1.4.0.
Copyright (c) MONAI Consortium. Licensed under Apache-2.0; see the
[core attribution and full MONAI license](packages/core/THIRD_PARTY_NOTICES.md).
The native NumPy/MLX implementations and their restricted APIs are MedMLX
modifications. The core is also distributed separately as `medmlx-core`.

## Dependencies and model runtimes

The `medmlx`, core and conversion environments declare their dependencies in
[pyproject.toml](pyproject.toml),
[packages/core/pyproject.toml](packages/core/pyproject.toml) and
[conversion/pyproject.toml](conversion/pyproject.toml). Installed dependencies
retain their respective licenses.

Model runtime repositories register independently through `medmlx.models`.
Their code, checkpoints, tokenizer assets and datasets retain their original
terms; installing a `medmlx` extra does not relicense those materials.

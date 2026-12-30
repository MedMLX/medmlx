<div align="center">

# medmlx-core

Shared MLX building blocks for MedMLX medical imaging models on Apple Silicon.

[![PyPI](https://img.shields.io/pypi/v/medmlx-core)](https://pypi.org/project/medmlx-core/)
[![Downloads](https://raw.githubusercontent.com/MedMLX/.github/badges/medmlx-core.svg)](https://github.com/MedMLX/.github/blob/badges/README.md)
[![MedMLX](https://img.shields.io/badge/MedMLX-core-A51C30)](https://github.com/MedMLX/medmlx)

[MedMLX](https://github.com/MedMLX/medmlx) · [Get started](https://medmlx.org/get-started/) · [Browse models](https://medmlx.org/models/) · [Weights](https://huggingface.co/MedMLX)

**Apple Silicon · Metal · Python 3.13 / 3.14** · [uv](https://docs.astral.sh/uv/)

</div>

- 3D convolutions, resampling and sliding-window inference
- Tensor layouts, precision helpers and shared Metal primitives
- Managed Hugging Face weights and NIfTI volume I/O

## Quick start

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install medmlx-core
```

Run a volume through overlapping patches:

```python
import numpy as np
from medmlx_core import sliding_window_inference

volume = np.ones((1, 1, 32, 32, 32), dtype=np.float32)
output = sliding_window_inference(
    volume,
    roi_size=(16, 16, 16),
    sw_batch_size=1,
    predictor=lambda patch: patch * 2,
)
print(output.shape)  # (1, 1, 32, 32, 32)
```

Arrays use batch, channel, depth, height and width axes. Replace the predictor with your model.

For 3D float32 models that select classes on the input grid, `sliding_window_labels`
blends overlapping scores on Metal and returns only the uint16 class indices.
It uses the first channel in a tie. Use `sliding_window_inference` when probabilities
or scores need resampling, thresholding or ensembling before class selection.

The `nifti` extra supplies nibabel for `medmlx_core.volumes`,
and the `postprocess` extra supplies SciPy for connected-component filtering.

## Automatic model folders

Registered runtimes call `weights_dir(model_id)` when their optional
`weights_path` is omitted:

```python
from medmlx_core.weights import pinned_revision, weights_dir, weights_revision

folder = weights_dir("mlx-segment-ct")
revision = weights_revision(folder)
```

The published model repository, or the relevant files within it, downloads on first
use and is reused offline afterwards. Partial downloads resume. The returned folder
contains plain files; the runner selects its own files and records the revision in
run details. Explicit user folders bypass downloads and retain their supplied paths.

Registered bundles use the weight revisions documented by their runtime releases
and linked model cards. Hub `main` updates do not change those downloads or their
label maps. Unlisted model IDs resolve `MedMLX/<model_id>` at `main` once on first
use.

A folder without a matching revision marker needs network access once: files that
already match the selected revision are kept and the rest are downloaded.
`refresh=True` downloads every file again. Both raise `AssetNotReadyError` when the
Hub cannot be reached.

When a bundle holds several model folders, pass `folders` to download only the ones
a run needs. Later calls add the rest without repeating a download:

```python
folder = weights_dir("totalsegmentator", folders=["297"])  # fast mode only
revision = pinned_revision("totalsegmentator")
```

`model_folder` and `cached_weights` take the same argument. The folder's own revision
marker is written once the whole bundle is present, so record `pinned_revision` for
these downloads.

Check the cache without downloading:

```python
from medmlx_core.weights import cached_weights, weights_revision

folder = cached_weights("mlx-segment-ct")  # Path or None
revision = None if folder is None else weights_revision(folder)
```

`cached_weights` uses the same cache paths and completion checks as `weights_dir`,
including pinned revisions and companion files. It respects `MEDMLX_ASSET_CACHE`
and takes no locks, creates no directories and writes no files. Models without
automatic weights return `None`.

Pass `progress=callback` for status strings, or `download_progress=callback` for
`DownloadProgress` dictionaries with `message`, `model_id`, `bytes` and `total_bytes`.
Byte counts include resumed file bytes. Totals can grow as the Hub discovers files;
unknown totals are `None`. Updates arrive at most twice a second per model, plus a
final event when the download stops, including on interruption. Hub progress bars
stay silent.

## License

Apache-2.0; license and third-party notices are included in the distribution.

"""Assertions for provider pytest fixtures that exercise a complete model run."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from medmlx_core.geometry import same_grid
from medmlx_core.outputs import CheckedOutputs, validate_outputs
from medmlx_core.volumes import read_volume


@dataclass(frozen=True)
class MaskFixture:
    """Expected label names and source image for a small mask-producing test case.

    grid_of is the expected artifact metadata, independent of the fixture image.
    Unnamed binary masks use 0 and 1. Background 0 may be unnamed.
    """

    reference: Path
    labels: Mapping[int, str]
    grid_of: str | None


def assert_provider_outputs(
    result: Mapping[str, object], *, roles: Collection[str],
    masks: Mapping[str, MaskFixture] | None = None, root: Path = Path("."),
) -> CheckedOutputs:
    """Check reported files and decode fixture masks to verify labels and spatial grids.

    Pass the roles expected for this case, including any non-image artifacts.
    Mask fixtures support 3D NIfTI, scalar raster masks and NumPy mask stacks
    whose last two axes are the height and width of a reference image.
    Relative result and reference paths resolve against the worker root.
    """
    checked = validate_outputs(result)
    assert set(checked.paths) == set(roles), f"Unexpected output roles: {set(checked.paths)}"
    for role, path in checked.paths.items():
        target = root / path
        assert target.is_file() and target.stat().st_size, f"{role}: missing or empty {target}"
    for role, fixture in (masks or {}).items():
        path = root / checked.paths[role]
        reference = root / fixture.reference
        artifact = checked.artifacts[role]
        assert artifact["kind"] in {"label_map", "binary_mask"}, f"{role}: unexpected mask kind"
        assert artifact.get("grid_of") == fixture.grid_of, f"{role}: incorrect grid_of"
        labels = {label["value"]: label["name"] for label in artifact.get("labels") or []}
        assert labels == fixture.labels, f"{role}: incorrect label names"
        if path.name.lower().endswith((".nii", ".nii.gz")):
            image = read_volume(reference, dtype=None)
            mask = read_volume(path, dtype=None)
            assert same_grid(mask.data.shape, mask.affine, image.data.shape, image.affine,
                             atol_mm=1e-5), f"{role}: incorrect voxel grid"
            values = np.unique(mask.data)
        else:
            from PIL import Image

            with Image.open(reference) as source:
                size = source.size
            if path.suffix.lower() == ".npy":
                pixels = np.load(path, allow_pickle=False)
                assert pixels.shape[-2:] == size[::-1], f"{role}: incorrect mask stack grid"
            else:
                with Image.open(path) as raster:
                    pixels = np.asarray(raster)
                assert pixels.shape == size[::-1], f"{role}: incorrect pixel grid"
            values = np.unique(pixels)
        allowed = {0, *labels}
        if not labels and artifact["kind"] == "binary_mask":
            allowed.add(1)
        assert np.isin(values, list(allowed)).all(), f"{role}: unexpected mask values {values}"
    return checked

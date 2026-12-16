"""Multi-organ reports must retain the single-label provider's spatial metadata."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from medmlx_core.errors import InvalidInputError

from medmlx.workflows.segment_radiomics import run
from tests._medical_images import ct_crop


@pytest.mark.parametrize("resample", [False, True])
def test_region_reports_match_independent_provider_runs(
    tmp_path: Path, resample: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("mlxradiomics")
    pytest.importorskip("totalsegmentator_mlx")
    from mlxradiomics.imaging.spatial import LoadedCase
    from mlxradiomics.medmlx import extract_case

    data = ct_crop((32, 32, 16))
    labels = np.zeros(data.shape, dtype=np.uint8)
    labels[3:9, 3:12, 4:10] = 3
    labels[20:30, 17:28, 6:15] = 6
    grid = np.diag([1.2, 1.1, 2.0, 1.0])
    image, mask = tmp_path / "image.nii.gz", tmp_path / "mask.nii.gz"
    nib.save(nib.Nifti1Image(data, grid), image)
    nib.save(nib.Nifti1Image(labels, grid), mask)
    params = tmp_path / "settings.yaml"
    spacing = "  resampledPixelSpacing: [1, 1, 1]\n" if resample else ""
    params.write_text(
        f"setting:\n  normalize: true\n{spacing}featureClass:\n  firstorder: [Mean, Variance]\n"
    )
    def segment(*, output_dir: Path, **kwargs: object) -> dict[str, object]:
        output_dir.mkdir()
        saved = output_dir / mask.name
        saved.write_bytes(mask.read_bytes())
        declared = [{"name": name, "value": value} for name, value in regions.items()]
        return {"outputs": {"mask": str(saved)}, "artifacts": {"mask": {"labels": declared}}}

    monkeypatch.setattr("totalsegmentator_mlx.medmlx.run", segment)
    stage = tmp_path / "output"
    regions = {"first": 3, "second": 6}
    run(image_path=image, structure=list(regions), case_id="=test", params_path=params,
        output_dir=stage)
    reports = json.loads((stage / "features.json").read_text())["regions"]
    with (stage / "features.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for (name, label), report, row in zip(regions.items(), reports, rows, strict=True):
        measured = extract_case(
            LoadedCase(image, mask), output_dir=tmp_path / name, params_path=params, label=label,
        )
        expected = json.loads(Path(measured["outputs"]["features"]).read_text())
        assert report == {"case_id": "=test", "structure": name, "label": label, "report": expected}
        assert row["case_id"] == "'=test" and row["structure"] == name
        assert row["label"] == str(label)
        assert list(row)[3:] == list(expected["features"])
        assert all(float(row[key]) == value for key, value in expected["features"].items())
    regions["absent"] = 7
    with pytest.raises(InvalidInputError, match="label"):
        run(image_path=image, structure=["first", "absent"], params_path=params,
            output_dir=tmp_path / "incomplete")
    assert not (tmp_path / "incomplete").exists()

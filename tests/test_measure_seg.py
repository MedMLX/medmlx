"""The exported mask and DICOM SEG use the same anatomy on the original CT slices."""

import json
from pathlib import Path
from typing import cast

import highdicom as hd
import nibabel as nib
import numpy as np
import pytest
from medmlx_core.outputs import artifact
from pydicom.filereader import dcmread

from medmlx import dicom_run
from medmlx.workflows import measure
from tests.dicom import write_series


def test_kits23_sparse_labels_survive_measurement_and_seg_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ct, out = tmp_path / "ct", tmp_path / "result"
    write_series(
        ct, 1, "CT", "Portal venous", FrameOfReferenceUID="1.2.3.4", SliceThickness=1,
        PixelSpacing=[1, 1], Rows=25, Columns=48, RescaleType="HU",
        PixelData=np.full((25, 48), 120, dtype="<u2").tobytes(),
    )
    # One mL per structure. Swapping sides between slices makes a reversed
    # source order visible, even when both volumes and names are correct.
    mask = np.zeros((48, 25, 2), np.uint8)
    mask[1:21, :, 0] = mask[26:46, :, 1] = 1
    mask[1:21, :, 1] = mask[26:46, :, 0] = 3

    def predict_mask(_runner: object, arguments: dict[str, str]) -> dict[str, object]:
        scan = cast(nib.Nifti1Image, nib.load(arguments["image_path"]))
        path = Path(arguments["output_dir"]) / "mask.nii.gz"
        path.parent.mkdir()
        image = nib.Nifti1Image(mask, scan.affine)
        image.header.set_xyzt_units("mm")
        nib.save(image, path)
        return {
            "outputs": {"mask": str(path)},
            "artifacts": {"mask": artifact(
                kind="label_map", coordinate_space="image_physical", grid_of="image_path",
                labels=[{"value": 1, "name": "kidney"}, {"value": 2, "name": "kidney tumor"},
                        {"value": 3, "name": "kidney cyst"}],
            )},
            "details": {"training_labels": {"kidney": [1, 2, 3], "masses": [2, 3], "tumor": 2}},
        }

    monkeypatch.setattr(measure, "run_provider", predict_mask)
    model = "nnunet-kits2023"
    dicom_run.run_with_dicom(measure.run, {
        "image_path": str(ct), "output_dir": str(out), "model_id": model,
        "preset": "kidneys", "preview": False,
    }, model_id="measure")
    report = json.loads((out / "measurements.json").read_text())
    assert report["geometry"]["spacing_mm"] == [1, 1, 1]
    assert report["geometry"]["units"] == "mm"
    assert report["summary"]["total_kidney_volume_ml"] == 2
    assert report["summary"]["total_cyst_volume_ml"] == 1
    assert report["summary"]["left_kidney_ml"] is None
    assert report["summary"]["right_kidney_ml"] is None
    assert report["source"]["image_path"] == ct.resolve().as_posix()
    assert report["source"]["series_uid"] == report["source"]["seg_series_uid"] == "1.2.1.1"
    saved = cast(nib.Nifti1Image, nib.load(report["source"]["mask_path"]))
    np.testing.assert_array_equal(saved.affine, np.diag([-1, -1, 1, 1]))
    np.testing.assert_array_equal(saved.dataobj, mask)
    measure.run(
        mask_path=report["source"]["mask_path"], model_id=model, preset="kidneys",
        output_dir=tmp_path / "reload", preview=False,
    )
    again = json.loads((tmp_path / "reload/measurements.json").read_text())
    assert again["summary"] == report["summary"]
    assert again["geometry"] == report["geometry"]

    seg = hd.seg.Segmentation.from_dataset(dcmread(out / "seg.dcm"))
    assert seg.StudyInstanceUID == "1.2.1" and seg.FrameOfReferenceUID == "1.2.3.4"
    assert seg.ReferencedSeriesSequence[0].SeriesInstanceUID == "1.2.1.1"
    shared = seg.SharedFunctionalGroupsSequence[0]
    measures = shared.PixelMeasuresSequence[0]
    assert measures.PixelSpacing == [1, 1] and measures.SliceThickness == 1
    assert shared.PlaneOrientationSequence[0].ImageOrientationPatient == [1, 0, 0, 0, 1, 0]
    assert [(s.SegmentNumber, s.SegmentLabel) for s in seg.SegmentSequence] == [
        (1, "kidney"), (2, "kidney cyst"),
    ]
    pixels = seg.get_pixels_by_source_instance(["1.2.1.1.1", "1.2.1.1.2"], segment_numbers=[1, 2])
    for index, value in enumerate((1, 3)):
        np.testing.assert_array_equal(pixels[..., index], mask.transpose(2, 1, 0) == value)

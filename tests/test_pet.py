"""Convert PET from Bq/mL to SUV, and refuse PET that is not SUV."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import anyio
import nibabel as nib
import numpy as np
import pytest
from mcp import Client
from pydicom.dataset import Dataset
from pydicom.filereader import dcmread
from pydicom.uid import ImplicitVRLittleEndian

import medmlx
from medmlx import dicom_run
from medmlx.payloads import JsonValue, RunCheck
from medmlx.pet import require_suv
from medmlx.registry import ModelSpec
from medmlx.server import build_server
from tests.conftest import tool_json
from tests.dicom import write_series

# 70 kg, 370 MBq of fluorine-18 injected one hour before the scan:
# 70,000 g / (370e6 Bq * 2 ** (-3600 / 6586.2)) = 2.76336e-4 g/Bq.
_FACTOR = 2.76336e-4
_CARBON, _SUPERSCRIPT = Dataset(), Dataset()
_CARBON.CodeMeaning = "^11^Carbon"
_ZIRCONIUM = {
    "RadiopharmaceuticalCodeSequence": None, "Radiopharmaceutical": "Zr-89 trastuzumab",
    "RadionuclideHalfLife": 282280.0,
}
_SUPERSCRIPT.SpecificCharacterSet, _SUPERSCRIPT.CodeMeaning = "ISO_IR 192", "¹¹C"
_SUV_INPUT = """
THRESHOLD["input_requirements"] = [{"images": {
    "image_path": {"modality": "PET", "tracer": "FDG", "units": "SUV"},
}}]
"""


def _pet(
    folder: Path, *, agent: dict[str, object] | None = None,
    headers: dict[str, object] | None = None,
) -> None:
    """Write a two-slice Bq/mL series that holds every header the SUV scale needs."""
    tracer, code = Dataset(), Dataset()
    code.CodingSchemeDesignator, code.CodeValue = "SCT", "35321007"
    fields: dict[str, object] = {
        "RadiopharmaceuticalCodeSequence": [code], "RadionuclideTotalDose": 370e6,
        "RadionuclideHalfLife": 6586.2, "RadiopharmaceuticalStartTime": "100000",
    }
    for key, value in {**fields, **(agent or {})}.items():
        setattr(tracer, key, value)
    attributes: dict[str, object] = {
        "Units": "BQML", "CorrectedImage": ["ATTN", "SCAT", "DECY"], "DecayCorrection": "START",
        "PatientWeight": 70, "SeriesDate": "20250102", "SeriesTime": "110000",
        "AcquisitionDate": "20250102", "AcquisitionTime": "110000", "PixelSpacing": [1, 1],
        "RescaleSlope": 1, "RescaleIntercept": 0,
        "PixelData": np.array([0, 1000, 5000, 20000], dtype=np.uint16).tobytes(),
        "RadiopharmaceuticalInformationSequence": [tracer],
    }
    write_series(folder, 1, "PT", "FDG PET", study=1, **{**attributes, **(headers or {})})


def _voxels(path: Path) -> tuple[str, list[float]]:
    image = cast(nib.Nifti1Image, nib.load(path))
    note = image.header["descrip"].tobytes().decode().strip("\0")
    return note, np.unique(np.asarray(image.dataobj)).tolist()


def test_bqml_series_becomes_suv_and_source_units_stay_available(tmp_path: Path) -> None:
    _pet(tmp_path / "pet")
    row, = medmlx.list_dicom_series(tmp_path / "pet")
    assert row["image_input"] == {"modality": "PET", "units": "SUV", "tracer": "FDG"}
    assert row.get("stored_units") == "BQML"

    result = medmlx.convert_dicom(tmp_path / "pet", tmp_path / "suv.nii.gz")
    assert result.get("units") == "SUV" and result.get("decay_seconds") == 3600
    assert result.get("suv_factor") == pytest.approx(_FACTOR, rel=1e-5)
    note, values = _voxels(tmp_path / "suv.nii.gz")
    assert note == "PET units: SUV"
    assert values == pytest.approx([0, 0.276336, 1.38168, 5.52672], rel=1e-5)

    kept = medmlx.convert_dicom(tmp_path / "pet", tmp_path / "bq.nii.gz", pet_units="source")
    assert kept.get("units") == "BQML" and "suv_factor" not in kept
    assert _voxels(tmp_path / "bq.nii.gz") == ("PET units: BQML", [0, 1000, 5000, 20000])


@pytest.mark.parametrize(("agent", "headers", "seconds"), [
    # A series time after the first acquisition was rewritten by later processing.
    ({}, {"SeriesTime": "150000"}, 3600),
    # The scanner started the series before the first bed position.
    ({}, {"AcquisitionTime": "110500"}, 3600),
    # Images already corrected to the injection time need no further decay.
    ({}, {"DecayCorrection": "ADMIN"}, 0),
    # A full timestamp allows an injection on the day before the scan.
    ({"RadiopharmaceuticalStartDateTime": "20250101233000",
      "RadiopharmaceuticalStartTime": "233000"},
     {"SeriesTime": "003000", "AcquisitionTime": "003000"}, 3600),
    # 9:00 six hours behind UTC is 10:00 on a scanner that is five hours behind.
    ({"RadiopharmaceuticalStartDateTime": "20250102090000-0600",
      "RadiopharmaceuticalStartTime": None}, {"TimezoneOffsetFromUTC": "-0500"}, 3600),
    ({"RadiopharmaceuticalStartDateTime": "20250102"}, {}, 3600),
    ({"RadiopharmaceuticalStartDateTime": "2025010210"}, {}, 3600),
    ({}, {"DecayCorrection": "ADMIN", "AcquisitionDate": None, "AcquisitionTime": None}, 0),
    # The first image was acquired 20 minutes into the scan and corrected back to its start.
    ({}, {"AcquisitionTime": "112000", "DecayFactor": 1.14, "ActualFrameDuration": 120000}, 3600),
    ({"Radiopharmaceutical": "18F-FDG"}, {"PixelPaddingValue": 0}, 3600),
    # A frame without a length, and a kit number that names no carbon-11.
    ({}, {"AcquisitionTime": "112000", "DecayFactor": 1.14, "ActualFrameDuration": 0}, 3600),
    ({"RadiopharmaceuticalCodeSequence": None, "Radiopharmaceutical": "PSMA-11 cold kit"},
     {}, 3600),
])
def test_decay_runs_from_injection_to_the_images_reference_time(
    tmp_path: Path, agent: dict[str, object], headers: dict[str, object], seconds: float,
) -> None:
    _pet(tmp_path / "pet", agent=agent, headers=headers)
    result = medmlx.convert_dicom(tmp_path / "pet", tmp_path / "suv.nii")
    assert result.get("decay_seconds") == seconds
    expected = _FACTOR if seconds else 70_000 / 370e6
    assert result.get("suv_factor") == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize(("agent", "headers", "reason"), [
    ({}, {"PatientWeight": None}, "PatientWeight"),
    ({}, {"PatientWeight": 0}, "PatientWeight"),
    ({"RadionuclideTotalDose": None}, {}, "RadionuclideTotalDose"),
    ({"RadionuclideTotalDose": 370}, {}, "too small to be in Bq"),
    ({"RadionuclideHalfLife": None}, {}, "RadionuclideHalfLife"),
    ({"RadiopharmaceuticalStartTime": None}, {}, "RadiopharmaceuticalStartTime"),
    ({"RadiopharmaceuticalStartTime": "120000"}, {}, "does not precede the scan"),
    ({"RadiopharmaceuticalStartDateTime": "20250102093000"}, {}, "disagree"),
    ({"RadiopharmaceuticalStartDateTime": "2025010209"}, {}, "disagree"),
    ({}, {"CorrectedImage": ["DECY"]}, "attenuation correction"),
    ({}, {"CorrectedImage": "ATTN"}, "decay correction"),
    ({}, {"DecayCorrection": "NONE"}, "DecayCorrection"),
    ({}, {"Units": "CNTS"}, "stored units are CNTS"),
    ({}, {"Units": "GML", "SUVType": "LBM"}, "stored units are SUVLBM"),
    ({}, {"Units": "SUV", "SUVType": "LBM"}, "stored units are SUVLBM"),
    ({}, {"PatientWeight": 70000}, "too large to be in kg"),
    ({"RadionuclideTotalDose": 370e9}, {}, "too large to be in Bq"),
    ({"RadionuclideHalfLife": 109.77}, {}, "known PET nuclide"),
    ({"RadionuclideHalfLife": 395172}, {}, "known PET nuclide"),
    ({"RadiopharmaceuticalStartDateTime": "20250102", "RadiopharmaceuticalStartTime": None}, {},
     "missing RadiopharmaceuticalStartTime"),
    ({"RadiopharmaceuticalStartTime": "10"}, {}, "no minutes"),
    # Zirconium-89 is often imaged days after the injection, so a time alone is not enough.
    ({**_ZIRCONIUM, "RadiopharmaceuticalStartTime": "100000"}, {},
     "missing RadiopharmaceuticalStartDateTime"),
    ({"RadiopharmaceuticalStartDateTime": "20251345100000"}, {},
     "invalid RadiopharmaceuticalStartDateTime"),
    ({"RadiopharmaceuticalStartDateTime": "20250102100000-0600",
      "RadiopharmaceuticalStartTime": None}, {}, "TimezoneOffsetFromUTC"),
    ({}, {"RescaleSlope": 0}, "RescaleSlope"),
    ({}, {"PixelPaddingValue": 65535}, "PixelPaddingValue"),
    ({}, {"PixelPaddingValue": 0, "PixelPaddingRangeLimit": 1000}, "PixelPaddingValue"),
    ({}, {"PixelPaddingValue": 0, "RescaleIntercept": 1000}, "PixelPaddingValue"),
    ({}, {"PatientWeight": 1e-6}, "too small to be in kg"),
    # The half-life of carbon-11 with a tracer coded or named as another nuclide.
    ({"RadionuclideHalfLife": 1221.6}, {}, "named tracer"),
    ({"RadiopharmaceuticalCodeSequence": None, "Radiopharmaceutical": "Ga-68 PSMA-11",
      "RadionuclideHalfLife": 1221.6}, {}, "named tracer"),
    *(({"RadiopharmaceuticalCodeSequence": None, "Radiopharmaceutical": name,
        "RadionuclideHalfLife": 1221.6}, {}, "named tracer")
      for name in ("F18FDG", "NaF-18", "18-FDOPA", "68-GaDOTATATE")),
    ({"RadionuclideCodeSequence": [_SUPERSCRIPT]}, {"SpecificCharacterSet": "ISO_IR 192"},
     "named tracer"),
    ({}, {"DecayFactor": 1.14, "ActualFrameDuration": 0}, "started before this series"),
    ({"RadionuclideCodeSequence": [_CARBON], "RadionuclideHalfLife": 1221.6}, {}, "named tracer"),
    # Corrected to the time of the image, 20 minutes after the series started.
    ({}, {"AcquisitionTime": "112000", "DecayFactor": 1.006, "ActualFrameDuration": 120000},
     "a later time than the series start"),
    ({}, {"DecayFactor": 0}, "invalid DecayFactor"),
    # Corrected for 20 minutes that neither the series nor the acquisition time shows.
    ({}, {"SeriesTime": "150000", "AcquisitionTime": "112000", "DecayFactor": 1.14,
          "ActualFrameDuration": 120000}, "started before this series"),
])
def test_pet_without_a_reliable_scale_is_refused(
    tmp_path: Path, agent: dict[str, object], headers: dict[str, object], reason: str,
) -> None:
    _pet(tmp_path / "pet", agent=agent, headers=headers)
    target = tmp_path / "suv.nii.gz"
    with pytest.raises(ValueError, match=reason) as error:
        medmlx.convert_dicom(tmp_path / "pet", target)
    assert "--pet-units source" in str(error.value) and not target.exists()
    row, = medmlx.list_dicom_series(tmp_path / "pet")
    assert (row["image_input"] or {}).get("units") != "SUV"
    assert medmlx.convert_dicom(tmp_path / "pet", target, pet_units="source")


def test_signed_padding_is_read_as_signed(tmp_path: Path) -> None:
    for padding, intercept in ((-1000, "1"), (-32768, "-32.768")):
        folder = tmp_path / str(padding)
        _pet(folder, headers={
            "Units": "GML", "PixelRepresentation": 1, "PixelPaddingValue": padding,
            "RescaleSlope": "0.001", "RescaleIntercept": intercept,
            "PixelData": np.array([padding, 0, 1000, 2000], dtype=np.int16).tobytes(),
        })
        for path in folder.iterdir():
            image = dcmread(path)
            image.file_meta.TransferSyntaxUID = ImplicitVRLittleEndian
            image.save_as(path, implicit_vr=True, little_endian=True)
    result = medmlx.convert_dicom(tmp_path / "-1000", tmp_path / "suv.nii")
    assert result.get("units") == "SUV"
    with pytest.raises(ValueError, match="PixelPaddingValue"):
        medmlx.convert_dicom(tmp_path / "-32768", tmp_path / "bad.nii")


def test_injection_days_before_the_scan_keeps_its_decay(tmp_path: Path) -> None:
    _pet(tmp_path / "pet", agent={
        **_ZIRCONIUM, "RadiopharmaceuticalStartDateTime": "20241228100000",
    })
    result = medmlx.convert_dicom(tmp_path / "pet", tmp_path / "suv.nii")
    seconds = 5 * 86400 + 3600
    assert result.get("decay_seconds") == seconds
    assert result.get("suv_factor") == pytest.approx(
        70_000 / (370e6 * 2 ** (-seconds / 282280)), rel=1e-9,
    )


def test_unreadable_dates_are_refused_without_their_values(tmp_path: Path) -> None:
    _pet(tmp_path / "pet", headers={"SeriesDate": "2025-01-02"})
    with pytest.raises(ValueError, match="invalid SeriesDate") as error:
        medmlx.convert_dicom(tmp_path / "pet", tmp_path / "suv.nii")
    row, = medmlx.list_dicom_series(tmp_path / "pet")
    assert "2025-01-02" not in str(error.value) + json.dumps(row["review"])


def test_every_image_must_fit_the_assumed_scan_start(tmp_path: Path) -> None:
    _pet(tmp_path / "pet", headers={
        "SeriesTime": "150000", "AcquisitionTime": "112000", "ActualFrameDuration": 120000,
    })
    path = tmp_path / "pet/1-1.dcm"
    second = dcmread(path)
    second.DecayFactor = 1.14
    second.save_as(path)
    with pytest.raises(ValueError, match="started before this series"):
        medmlx.convert_dicom(tmp_path / "pet", tmp_path / "suv.nii")


@pytest.mark.parametrize(("headers", "reason"), [
    ({"RescaleSlope": 0}, "RescaleSlope"), ({"PixelPaddingValue": 65535}, "PixelPaddingValue"),
    ({}, "values reach 20,000, too high for SUV"),
])
def test_series_labeled_suv_must_hold_suv(
    tmp_path: Path, headers: dict[str, object], reason: str,
) -> None:
    _pet(tmp_path / "pet", headers={"Units": "GML", **headers})
    target = tmp_path / "suv.nii"
    with pytest.raises(ValueError, match=reason):
        medmlx.convert_dicom(tmp_path / "pet", target)
    # Discovery reads headers only, so it cannot know the largest value.
    row, = medmlx.list_dicom_series(tmp_path / "pet")
    assert bool(headers) == ("PET values are not confirmed as SUV" in row["review"])
    kept = medmlx.convert_dicom(tmp_path / "pet", target, pet_units="source")
    assert kept.get("units") == "unconfirmed SUV"
    with pytest.raises(ValueError, match="not SUV"):
        require_suv(cast(nib.Nifti1Image, nib.load(target)))


def test_suv_limit_applies_after_scaling_and_on_full_tagged_reads(tmp_path: Path) -> None:
    _pet(tmp_path / "pet", headers={"DecayCorrection": "ADMIN"},
         agent={"RadionuclideTotalDose": 1e6})
    target = tmp_path / "suv.nii"
    with pytest.raises(ValueError, match="1,400, too high for SUV"):
        medmlx.convert_dicom(tmp_path / "pet", target)
    assert not target.exists()
    medmlx.convert_dicom(tmp_path / "pet", target, pet_units="source")
    assert _voxels(target) == ("PET units: BQML", [0, 1000, 5000, 20000])

    image = nib.Nifti1Image(np.full((2, 2, 2), 1400, dtype=np.float32), np.eye(4))
    image.header["descrip"] = "PET units: SUV"
    assert require_suv(image, header_only=True)
    with pytest.raises(ValueError, match="1,400, too high for SUV"):
        require_suv(image)


def test_series_already_in_suv_keeps_its_values(tmp_path: Path) -> None:
    # 9 * 0.001 - 0.009 is 9e-19 in floating point, and this padding still means no uptake.
    _pet(tmp_path / "pet", headers={
        "Units": "GML", "RescaleSlope": "0.001", "RescaleIntercept": "-0.009",
        "PixelPaddingValue": 9,
        "PixelData": np.array([9, 1009, 5009, 20009], dtype=np.uint16).tobytes(),
    })
    assert medmlx.convert_dicom(tmp_path / "pet", tmp_path / "suv.nii").get("units") == "SUV"
    assert _voxels(tmp_path / "suv.nii") == (
        "PET units: SUV", pytest.approx([0, 1, 5, 20], abs=1e-6),
    )
    row, = medmlx.list_dicom_series(tmp_path / "pet")
    assert row["image_input"] == {"modality": "PET", "units": "SUV", "tracer": "FDG"}

    # A slice without a slope has the slope 1.
    _pet(tmp_path / "mixed", headers={
        "Units": "GML", "PixelData": np.array([1, 2, 3, 4], dtype=np.uint16).tobytes(),
    })
    path = tmp_path / "mixed/1-1.dcm"
    second = dcmread(path)
    del second.RescaleSlope
    second.save_as(path)
    assert medmlx.convert_dicom(tmp_path / "mixed", tmp_path / "mixed.nii").get("units") == "SUV"
    assert _voxels(tmp_path / "mixed.nii")[1] == [1, 2, 3, 4]


def test_slices_with_different_scales_keep_their_fractions(tmp_path: Path) -> None:
    folder = tmp_path / "pet"
    _pet(folder, headers={"PixelData": np.array([1, 3, 5, 7], dtype=np.uint16).tobytes()})
    second = dcmread(folder / "1-1.dcm")
    second.RescaleSlope = 0.5
    second.save_as(folder / "1-1.dcm")
    medmlx.convert_dicom(folder, tmp_path / "bq.nii.gz", pet_units="source")
    assert _voxels(tmp_path / "bq.nii.gz")[1] == [0.5, 1, 1.5, 2.5, 3, 3.5, 5, 7]
    medmlx.convert_dicom(folder, tmp_path / "suv.nii.gz")
    np.testing.assert_allclose(
        _voxels(tmp_path / "suv.nii.gz")[1],
        np.array([0.5, 1, 1.5, 2.5, 3, 3.5, 5, 7]) * _FACTOR, rtol=1e-5,
    )


def test_files_of_one_series_must_agree_on_units_and_scale(tmp_path: Path) -> None:
    for name, value, reason in (
        ("Units", "GML", "PET units differ"), ("RescaleSlope", 0, "RescaleSlope is missing"),
    ):
        _pet(tmp_path / name)
        path = tmp_path / name / "1-0.dcm"
        first = dcmread(path)
        setattr(first, name, value)
        first.save_as(path)
        for units in ("suv", "source"):
            with pytest.raises(ValueError, match=reason):
                medmlx.convert_dicom(tmp_path / name, tmp_path / "out.nii", pet_units=units)


def test_ct_keeps_its_voxel_type_and_memory_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    pixels = np.array([-1000, 0, 40, 300], dtype=np.int16).tobytes()
    write_series(tmp_path / "ct", 1, "CT", "Chest", PixelRepresentation=1, PixelSpacing=[1, 1],
                 RescaleSlope="1", RescaleIntercept="0", PixelData=pixels)
    path = tmp_path / "ct/1-1.dcm"
    second = dcmread(path)
    second.RescaleSlope = "1.0"
    second.save_as(path)
    medmlx.convert_dicom(tmp_path / "ct", tmp_path / "ct.nii")
    image = cast(nib.Nifti1Image, nib.load(tmp_path / "ct.nii"))
    assert image.get_data_dtype() == np.int16
    assert np.unique(np.asarray(image.dataobj)).tolist() == [-1000, 0, 40, 300]

    # Whole-number scales need no fractions, only a type that holds every value.
    for number, bits, intercept, dtype in (
        (1, 12, "-1", np.int16), (2, 16, "-1", np.int32), (3, 16, "-100000", np.int32),
        (4, 16, "3000000000", np.uint32),
    ):
        for name in ("1-0.dcm", "1-1.dcm"):
            header = dcmread(tmp_path / "ct" / name)
            header.BitsStored, header.HighBit = bits, bits - 1
            if dtype == np.uint32:
                header.PixelRepresentation = 0
            header.RescaleIntercept = intercept if name == "1-1.dcm" else "0"
            header.save_as(tmp_path / "ct" / name)
        medmlx.convert_dicom(tmp_path / "ct", tmp_path / f"{number}.nii")
        image = cast(nib.Nifti1Image, nib.load(tmp_path / f"{number}.nii"))
        assert image.get_data_dtype() == dtype
        slices = np.asarray(image.dataobj, dtype=np.int64)
        assert np.array_equal(slices[..., 1], slices[..., 0] + int(intercept))

    # Every fractional slice needs float32, even if the whole series uses one scale.
    for name in ("1-0.dcm", "1-1.dcm"):
        header = dcmread(tmp_path / "ct" / name)
        header.PixelRepresentation, header.RescaleIntercept, header.RescaleSlope = 1, "0", "0.5"
        header.save_as(tmp_path / "ct" / name)
    medmlx.convert_dicom(tmp_path / "ct", tmp_path / "half.nii")
    image = cast(nib.Nifti1Image, nib.load(tmp_path / "half.nii"))
    assert image.get_data_dtype() == np.float32
    assert np.unique(np.asarray(image.dataobj)).tolist() == [-500, 0, 20, 150]
    # Float32 cannot distinguish adjacent stored values above a very large intercept.
    path = tmp_path / "ct/1-1.dcm"
    header = dcmread(path)
    header.RescaleIntercept = "3000000000"
    header.save_as(path)
    medmlx.convert_dicom(tmp_path / "ct", tmp_path / "wide.nii")
    wide = cast(nib.Nifti1Image, nib.load(tmp_path / "wide.nii"))
    values = np.asarray(wide.dataobj, dtype=np.float64)
    np.testing.assert_array_equal(values[..., 1] - values[..., 0], 3e9)
    header.RescaleIntercept = "0"
    header.save_as(path)
    monkeypatch.setenv("MEDMLX_MAX_VOLUME_BYTES", "24")
    with pytest.raises(ValueError, match="requires 32 bytes"):
        medmlx.convert_dicom(tmp_path / "ct", tmp_path / "too-big.nii")


def test_frames_with_their_own_scale_are_refused(tmp_path: Path) -> None:
    write_series(tmp_path / "ct", 1, "CT", "Chest", PixelSpacing=[1, 1])
    (tmp_path / "ct/1-1.dcm").unlink()
    path = tmp_path / "ct/1-0.dcm"
    image = dcmread(path)
    frames: list[Dataset] = []
    for z, slope in enumerate((1, 0.5)):
        frame, plane, scale = Dataset(), Dataset(), Dataset()
        plane.ImagePositionPatient = [0, 0, z]
        scale.RescaleSlope, scale.RescaleIntercept = slope, 0
        frame.PlanePositionSequence, frame.PixelValueTransformationSequence = [plane], [scale]
        frames.append(frame)
    image.NumberOfFrames, image.PixelData = 2, bytes(16)
    image.PerFrameFunctionalGroupsSequence = frames
    image.save_as(path)
    with pytest.raises(ValueError, match="different rescale slopes"):
        medmlx.convert_dicom(tmp_path / "ct", tmp_path / "ct.nii")


def test_converted_units_follow_each_request(tmp_path: Path, model_site: Path) -> None:
    with (model_site / "fakemlx" / "__init__.py").open("a") as stream:
        stream.write(_SUV_INPUT)
    _pet(tmp_path / "pet")
    row, = medmlx.list_dicom_series(tmp_path / "pet")
    notes: list[str] = []

    def run(*, image_path: str) -> dict[str, object]:
        notes.append(_voxels(Path(image_path))[0])
        return {}

    # One session can give the same series to a model that wants SUV and one that does not.
    with dicom_run.DicomConversions() as cache:
        for model in ("", "threshold", ""):
            dicom_run.run_with_dicom(
                run, {"image_path": str(tmp_path / "pet")}, model_id=model,
                series_uid=row["series_uid"], conversions=cache,
            )
    assert notes == ["PET units: BQML", "PET units: SUV", "PET units: BQML"]


@pytest.mark.parametrize(("requirements", "names"), [
    ([{"images": {"pet_path": {"modality": "PET", "units": "suv"}}}], ("pet_path",)),
    ([{"images": {"image_path": {"modality": "PET", "units": "SUV"}}, "arguments": {"mode": "pet"}},
      {"images": {"image_path": {"modality": "CT"}}, "arguments": {"mode": "ct"}}],
     ("image_path",)),
    ([{"images": {"image_path": {"modality": "PET", "units": "SUV"}}}],
     ("baseline_path", "followup_path")),
])
def test_every_declared_suv_input_is_checked(
    tmp_path: Path, requirements: list[dict[str, object]], names: tuple[str, ...],
) -> None:
    spec = cast(ModelSpec, SimpleNamespace(input_requirements=json.dumps(requirements)))
    values = np.array([np.nan, 20000, 0, 1], dtype=np.float32).reshape(2, 2, 1)
    nib.save(nib.Nifti1Image(values, np.eye(4)), tmp_path / "bq.nii")
    nib.save(nib.Nifti1Image(values / 5000, np.eye(4)), tmp_path / "suv.nii")
    good: dict[str, object] = {"mode": "pet", **dict.fromkeys(names, "suv.nii")}
    assert dicom_run.check_suv_files(spec, good, tmp_path) == []
    assert dicom_run.check_suv_files(spec, good, tmp_path, header_only=True) == list(names)
    for name in names:
        with pytest.raises(ValueError, match=f"{name} requires PET in SUV: values reach 20,000"):
            dicom_run.check_suv_files(spec, {**good, name: "bq.nii"}, tmp_path)
    if len(requirements) > 1:
        other = {"mode": "ct", "image_path": "bq.nii"}
        assert dicom_run.check_suv_files(spec, other, tmp_path) == []


def test_workflow_settings_decide_whether_a_scan_must_be_suv(
    tmp_path: Path, model_site: Path,
) -> None:
    with (model_site / "fakemlx" / "__init__.py").open("a") as stream:
        stream.write("""
THRESHOLD["input_requirements"] = [
    {"images": {"image_path": {"modality": "PET", "units": "SUV"}}, "arguments": {"kind": "pet"}},
    {"images": {"image_path": {"modality": "CT"}}, "arguments": {"kind": "ct"}},
]
""")
    values = np.full((2, 2, 2), 20000, dtype=np.float32)
    path = tmp_path / "bq.nii"
    nib.save(nib.Nifti1Image(values, np.eye(4)), path)

    def run(**arguments: object) -> object:
        return arguments

    for workflow, names in (("measure", ["image_path"]),
                            ("compare-scans", ["baseline_path", "followup_path"])):
        for kind in ("pet", "ct"):
            arguments: dict[str, JsonValue] = {
                **dict.fromkeys(names, str(path)), "model_id": "threshold",
                "model_arguments": {"kind": kind},
            }
            if kind == "ct":
                assert dicom_run.run_with_dicom(run, arguments, model_id=workflow) == arguments
                continue
            with pytest.raises(ValueError, match="requires PET in SUV"):
                dicom_run.run_with_dicom(run, arguments, model_id=workflow)


def test_suv_models_refuse_supplied_activity_concentrations(
    tmp_path: Path, model_site: Path,
) -> None:
    with (model_site / "fakemlx" / "__init__.py").open("a") as stream:
        stream.write(_SUV_INPUT)
    _pet(tmp_path / "pet")
    medmlx.convert_dicom(tmp_path / "pet", tmp_path / "suv.nii.gz")
    medmlx.convert_dicom(tmp_path / "pet", tmp_path / "bq.nii.gz", pet_units="source")
    # Files from other converters carry no note, so their values decide.
    for name, scale in (("plain-suv", 1.0), ("plain-bq", 1 / _FACTOR)):
        source = cast(nib.Nifti1Image, nib.load(tmp_path / "suv.nii.gz"))
        nib.save(
            nib.Nifti1Image(np.asarray(source.dataobj, dtype=np.float32) * scale, source.affine),
            tmp_path / f"{name}.nii.gz",
        )

    def run(**arguments: object) -> object:
        return arguments

    for name, reason in (
        ("suv", None), ("plain-suv", None), ("bq", "values are BQML, not SUV"),
        ("plain-bq", "values reach 20,000, too high for SUV"),
    ):
        path = str(tmp_path / f"{name}.nii.gz")
        check = medmlx.check_run(
            "threshold", image_path=path, output_path=str(tmp_path / "out.nii.gz"),
        )
        if reason is None:
            assert "SUV" not in (check["reason"] or "")
            assert dicom_run.run_with_dicom(run, {"image_path": path}, model_id="threshold")
            continue
        assert check["run_ready"] is False and reason in (check["reason"] or "")
        with pytest.raises(ValueError, match=reason):
            dicom_run.run_with_dicom(run, {"image_path": path}, model_id="threshold")

    # A restricted check copies only the start of each file, too little to read the voxels.
    noise = np.random.default_rng(0).gamma(1, 1, (40, 40, 40)).astype(np.float32)
    nib.save(nib.Nifti1Image(noise, np.eye(4)), tmp_path / "large.nii.gz")

    async def preflight() -> None:
        async with Client(build_server(root=tmp_path, restrict_paths=True)) as client:
            check = tool_json(await client.call_tool("check_run", {
                "model_id": "threshold",
                "arguments": {"image_path": "large.nii.gz", "output_path": "out.nii.gz"},
            }), RunCheck)
            assert all(image["valid"] for image in check["image_checks"])
            assert (check["reason"] or "").endswith("The run checks that image_path is in SUV")

    anyio.run(preflight)

"""Match actual DICOM files to the inputs declared by installed providers."""

from __future__ import annotations

import json
from pathlib import Path

import anyio
import pytest
from mcp import Client
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import (
    CTImageStorage,
    ExplicitVRLittleEndian,
    MRImageStorage,
    PositronEmissionTomographyImageStorage,
)

import medmlx
from medmlx import cli
from medmlx.server import build_server


def _series(
    folder: Path, number: int, modality: str, description: str, *, study: int = 1,
    **attributes: object,
) -> None:
    """Write two classic slices with deterministic identifiers and acquisition attributes."""
    folder.mkdir(exist_ok=True)
    for z in range(2):
        image = Dataset()
        image.file_meta = FileMetaDataset()
        image.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        image.SOPClassUID = {
            "CT": CTImageStorage,
            "MR": MRImageStorage,
            "PT": PositronEmissionTomographyImageStorage,
        }[modality]
        image.Modality = modality
        image.ImageType = ["ORIGINAL", "PRIMARY", "AXIAL"]
        image.StudyInstanceUID = f"1.2.{study}"
        image.SeriesInstanceUID = f"1.2.{study}.{number}"
        image.SOPInstanceUID = f"1.2.{study}.{number}.{z + 1}"
        image.SeriesDescription = description
        image.ImagePositionPatient = [0, 0, z]
        image.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        image.InstanceNumber = z + 1
        image.Rows = image.Columns = 2
        image.SamplesPerPixel = 1
        image.PhotometricInterpretation = "MONOCHROME2"
        image.BitsAllocated = image.BitsStored = 16
        image.HighBit = 15
        image.PixelRepresentation = 0
        image.PixelData = bytes(8)
        for key, value in attributes.items():
            setattr(image, key, value)
        image.save_as(folder / f"{number}-{z}.dcm", enforce_file_format=True)


def test_header_evidence_and_conflicts(tmp_path: Path) -> None:
    from pydicom.filereader import dcmread

    _series(tmp_path, 1, "CT", "Portal-venous")
    _series(tmp_path, 2, "CT", "Non-enhanced")
    _series(tmp_path, 3, "CT", "ARTERIAL DELAYED")
    _series(tmp_path, 4, "CT", "Pre and post")
    _series(tmp_path, 5, "CT", "Scout")
    _series(tmp_path, 6, "CT", "Arterial", ContrastBolusAgentPhase="VENOUS")
    _series(tmp_path, 7, "CT", "Abdomen", ContrastBolusAgent="Iodine")
    _series(tmp_path, 8, "CT", "Excretory")
    _series(tmp_path, 9, "CT", "Abdomen", ContrastBolusAgentPhase="POST_CONTRAST")
    path = tmp_path / "8-1.dcm"
    header = dcmread(path)
    header.SeriesDescription = "Delayed"
    header.save_as(path)
    rows = medmlx.list_dicom_series(tmp_path)
    assert rows[0]["image_input"] == {
        "modality": "CT", "units": "HU", "contrast": "enhanced", "phase": "portal_venous",
    }
    assert rows[1]["image_input"] == {"modality": "CT", "units": "HU", "contrast": "noncontrast"}
    for row in [*rows[2:6], rows[7]]:
        assert row["image_input"] is None and row["review"] and row["suggested_path"] is None
    assert rows[6]["image_input"] == {"modality": "CT", "units": "HU"}
    assert rows[6]["review"]
    assert rows[8]["image_input"] == {"modality": "CT", "units": "HU", "contrast": "enhanced"}


def test_mri_and_pet_keep_sequence_tracer_and_units_separate(tmp_path: Path) -> None:
    _series(tmp_path, 1, "MR", "Axial T1 pre")
    _series(tmp_path, 2, "MR", "T1W post contrast")
    _series(tmp_path, 3, "MR", "T2 FLAIR")
    _series(tmp_path, 4, "MR", "Axial", AcquisitionContrast="DIFFUSION")
    _series(tmp_path, 5, "MR", "T1 T2")
    _series(tmp_path, 6, "MR", "T1", ContrastBolusAgent="Gadolinium")
    agent, code = Dataset(), Dataset()
    code.CodingSchemeDesignator, code.CodeValue = "SCT", "35321007"
    agent.RadiopharmaceuticalCodeSequence = [code]
    _series(tmp_path, 7, "PT", "PET", Units="GML", RadiopharmaceuticalInformationSequence=[agent])
    _series(tmp_path, 8, "PT", "SUV", Units="BQML", RadiopharmaceuticalInformationSequence=[agent])
    _series(tmp_path, 9, "PT", "FDG", Units="GML")
    rows = medmlx.list_dicom_series(tmp_path)
    assert [r["image_input"] and r["image_input"].get("sequence") for r in rows[:4]] == [
        "t1", "t1ce", "flair", "diffusion",
    ]
    assert all(r["image_input"] is None and r["review"] for r in rows[4:6])
    assert rows[6]["image_input"] == {"modality": "PET", "units": "SUV", "tracer": "FDG"}
    assert rows[7]["image_input"] == {"modality": "PET", "units": "BQML", "tracer": "FDG"}
    assert rows[8]["image_input"] == {"modality": "PET", "units": "SUV"}
    assert rows[7]["review"] and rows[8]["review"]


def test_dicom_match_by_study_with_conversion_plan(
    tmp_path: Path, model_site: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    with (model_site / "fakemlx" / "__init__.py").open("a") as stream:
        stream.write("""
THRESHOLD["input_requirements"] = [{"images": {
    "image_paths.t1": {"modality": "MRI", "sequence": "t1"},
    "image_paths.t2": {"modality": "MRI", "sequence": "t2"},
}, "same_grid": True}]
""")
    folder = tmp_path / "study"
    _series(folder, 1, "MR", "Axial T1")
    _series(folder, 2, "MR", "Axial T2", study=2)
    split = medmlx.list_dicom_series(folder)
    assert not medmlx.list_models(query="threshold", dicom_series=split)["models"]
    assert not medmlx.list_models(dicom_series=[])["models"]
    _series(folder, 3, "MR", "Axial T2")
    rows = medmlx.list_dicom_series(folder)
    result = medmlx.list_models(query="threshold", dicom_series=rows)
    plan, = result["models"][0].get("dicom_matches", [])
    assert plan["study_uid"] == "1.2.1" and plan["review"]
    assert plan["candidates"] == {"image_paths.t1": ["1.2.1.1"], "image_paths.t2": ["1.2.1.3"]}
    assert plan["input_arguments"] == {
        "image_paths": {"t1": "series-001.nii.gz", "t2": "series-002.nii.gz"},
    }
    assert cli.main(["models", "--query", "threshold", "--dicom-dir", str(folder)]) == 1
    assert json.loads(capsys.readouterr().out) == result

    async def check_server() -> None:
        async with Client(build_server(tmp_path, restrict_paths=True)) as client:
            found = await client.call_tool("list_models", {
                "query": "threshold", "dicom_dir": folder.name,
            })
            assert not found.is_error and found.structured_content == result
            refused = await client.call_tool("list_models", {"dicom_dir": ".."})
            assert refused.is_error and "path_outside_root" in str(refused.content)

    anyio.run(check_server)
    assert not list(tmp_path.rglob("*.nii.gz"))
    _series(folder, 4, "MR", "Sagittal T2")
    multiple = medmlx.list_models(query="threshold", dicom_series=medmlx.list_dicom_series(folder))
    ambiguous, = multiple["models"][0].get("dicom_matches", [])
    assert ambiguous["input_arguments"] is None
    assert ambiguous["candidates"]["image_paths.t2"] == ["1.2.1.3", "1.2.1.4"]

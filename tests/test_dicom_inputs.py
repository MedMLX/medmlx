"""Match actual DICOM files to the inputs declared by installed providers."""

from __future__ import annotations

import json
from pathlib import Path

import anyio
import pytest
from mcp import Client
from pydicom.dataset import Dataset

import medmlx
from medmlx import cli
from medmlx.dicom_inputs import series_grid
from medmlx.payloads import ModelListPagePayload
from medmlx.server import build_server
from tests.conftest import tool_json
from tests.dicom import write_series as _series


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
    unmatched = medmlx.list_models(query="threshold", dicom_series=split)
    assert not unmatched["models"]
    first, second = unmatched.get("unmatched_inputs", [])
    assert first["study_uid"] == "1.2.1" and second["study_uid"] == "1.2.2"
    assert first["missing"] == [{"image_paths.t2": {"modality": "MRI", "sequence": "t2"}}]
    assert second["missing"] == [{"image_paths.t1": {"modality": "MRI", "sequence": "t1"}}]
    manual = medmlx.list_models(
        query="threshold", available_inputs=[{"modality": "MRI", "sequence": "t1"}],
    )
    assert manual.get("unmatched_inputs") == [{**first, "study_uid": None}]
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
    # --dicom-dir and MCP dicom_dir list nested folders and report each series' folder.
    nested = medmlx.list_dicom_series(folder, recursive=True)
    assert cli.main(["models", "--query", "threshold", "--dicom-dir", str(folder)]) == 1
    assert json.loads(capsys.readouterr().out) == medmlx.list_models(
        query="threshold", dicom_series=nested,
    )

    async def check_server() -> None:
        async with Client(build_server(tmp_path, restrict_paths=True)) as client:
            found = await client.call_tool("list_models", {
                "query": "threshold", "dicom_dir": folder.name, "verbose": True,
            })
            payload = tool_json(found, ModelListPagePayload)
            assert payload["models"] == result["models"]
            assert payload.get("dicom_series") == [{**row, "folder": folder.name} for row in rows]
            refused = await client.call_tool("list_models", {"dicom_dir": ".."})
            assert refused.is_error and "path_outside_root" in str(refused.content)

    anyio.run(check_server)
    assert not list(tmp_path.rglob("*.nii.gz"))
    _series(folder, 4, "MR", "Sagittal T2")
    multiple = medmlx.list_models(query="threshold", dicom_series=medmlx.list_dicom_series(folder))
    ambiguous, = multiple["models"][0].get("dicom_matches", [])
    assert ambiguous["input_arguments"] is None
    assert ambiguous["candidates"]["image_paths.t2"] == ["1.2.1.3", "1.2.1.4"]


def test_clinical_derived_axial_and_adc_admission_rules(tmp_path: Path) -> None:
    # Clinical DERIVED\PRIMARY\AXIAL CT with explicit RescaleType=HU gets HU units.
    _series(
        tmp_path, 1, "CT", "Abdomen iterative recon",
        ImageType=["DERIVED", "PRIMARY", "AXIAL"], RescaleType="HU",
    )
    # DERIVED\PRIMARY\AXIAL CT without RescaleType stays admitted but keeps conservative HU review.
    _series(
        tmp_path, 2, "CT", "Abdomen iterative recon unconfirmed",
        ImageType=["DERIVED", "PRIMARY", "AXIAL"],
    )
    # Clinical MRI ADC maps (both DERIVED\PRIMARY\AXIAL and DERIVED\PRIMARY\DIFFUSION\ADC).
    _series(
        tmp_path, 3, "MR", "DWI ADC",
        ImageType=["DERIVED", "PRIMARY", "DIFFUSION", "ADC"],
        AcquisitionContrast="DIFFUSION",
    )
    _series(
        tmp_path, 4, "MR", "Apparent Diffusion Coefficient",
        ImageType=["DERIVED", "PRIMARY", "AXIAL"],
    )
    # Rejected localizer, secondary, non-axial derived, MIP, MPR, subtraction.
    _series(tmp_path, 5, "CT", "Abdomen", ImageType=["DERIVED", "SECONDARY", "AXIAL"])
    _series(tmp_path, 6, "CT", "Abdomen", ImageType=["ORIGINAL", "PRIMARY", "LOCALIZER"])
    _series(tmp_path, 7, "CT", "Abdomen", ImageType=["DERIVED", "PRIMARY", "OTHER"])
    _series(tmp_path, 8, "CT", "Chest MIP", ImageType=["DERIVED", "PRIMARY", "AXIAL"])
    _series(tmp_path, 9, "MR", "Coronal MPR", ImageType=["DERIVED", "PRIMARY", "AXIAL"])
    _series(tmp_path, 10, "MR", "T1 Subtraction", ImageType=["DERIVED", "PRIMARY", "AXIAL"])

    _series(tmp_path, 11, "MR", "t1_mpr_ns_sag_p2_iso", ImageType=["ORIGINAL", "PRIMARY", "M"])
    _series(tmp_path, 12, "MR", "t1_mpr_sag", ImageType=["ORIGINAL", "PRIMARY", "MPR"])
    rows = {row["series_uid"]: row for row in medmlx.list_dicom_series(tmp_path)}
    assert rows["1.2.1.11"]["image_input"] == {"modality": "MRI", "sequence": "t1"}
    assert rows["1.2.1.12"]["image_input"] is None
    assert rows["1.2.1.1"]["image_input"] == {"modality": "CT", "units": "HU"}
    assert "CT units unconfirmed" not in rows["1.2.1.1"]["review"]
    assert rows["1.2.1.2"]["image_input"] == {"modality": "CT"}
    assert "CT units unconfirmed" in rows["1.2.1.2"]["review"]
    assert rows["1.2.1.3"]["image_input"] == {"modality": "MRI", "sequence": "adc"}
    assert rows["1.2.1.4"]["image_input"] == {"modality": "MRI", "sequence": "adc"}
    for idx in range(5, 11):
        row = rows[f"1.2.1.{idx}"]
        assert row["image_input"] is None and row["review"] and row["suggested_path"] is None


def test_contrast_and_sequence_disambiguation_guards(tmp_path: Path) -> None:
    # Ambiguous minus-C descriptions must trigger review rather than t1ce.
    _series(tmp_path, 1, "MR", "T1-C")
    _series(tmp_path, 2, "MR", "T1 -C")
    # Cervical spine "C-SPINE" / "C SPINE" must stay unenhanced T1, never t1ce.
    _series(tmp_path, 3, "MR", "SAG T1 C-SPINE")
    _series(tmp_path, 4, "MR", "AX T1 C SPINE")
    # Procedure/surgical timing words must not infer IV contrast.
    _series(tmp_path, 5, "CT", "CT Abdomen Post-Op")
    _series(tmp_path, 6, "CT", "CT Abdomen Pre-Op")
    _series(tmp_path, 7, "CT", "CT Liver Pre-ablation")
    _series(tmp_path, 8, "CT", "CT Liver Post-ablation")
    _series(tmp_path, 9, "CT", "CT Lung Post-biopsy")
    _series(tmp_path, 10, "CT", "CT Abdomen Post-Op Portal Venous")
    # w/o and w/ normalize cleanly before stripping slashes.
    _series(tmp_path, 11, "CT", "CT Abdomen w/o contrast")
    _series(tmp_path, 12, "CT", "CT Abdomen w/ contrast")
    _series(tmp_path, 13, "CT", "CT Abdomen w/ and w/o contrast")
    # PET admission bypasses CT/MR multiphase contrast rejection.
    _series(tmp_path, 14, "PT", "PET multiphase", Units="GML")
    _series(tmp_path, 15, "MR", "AX T1 C_SPINE")
    _series(tmp_path, 16, "MR", "T1_C_SPINE")
    # Combined with/without descriptions must never resolve to one contrast state.
    _series(tmp_path, 17, "CT", "CT Abdomen W & W/O Contrast")
    _series(tmp_path, 18, "CT", "CT Abdomen W+WO Contrast")
    _series(tmp_path, 19, "CT", "CT Abdomen w/o & w/ contrast")
    _series(tmp_path, 20, "MR", "AX T1 W&W/O CONTRAST", ContrastBolusAgent="Gadolinium")
    _series(tmp_path, 21, "CT", "CT Abdomen with/without contrast")
    # A later "w/" that does not refer to contrast keeps the noncontrast reading.
    _series(tmp_path, 22, "CT", "CT Abdomen w/o contrast w/ 3D recon")

    rows = {row["series_uid"]: row for row in medmlx.list_dicom_series(tmp_path)}
    for number in (1, 2, 13, 17, 18, 19, 20, 21):
        row = rows[f"1.2.1.{number}"]
        assert row["image_input"] is None and row["review"]
    for uid in ("1.2.1.3", "1.2.1.4", "1.2.1.15", "1.2.1.16"):
        assert rows[uid]["image_input"] == {"modality": "MRI", "sequence": "t1"}
    for uid in ("1.2.1.5", "1.2.1.6", "1.2.1.7", "1.2.1.8", "1.2.1.9"):
        assert rows[uid]["image_input"] == {"modality": "CT", "units": "HU"}
    assert rows["1.2.1.10"]["image_input"] == {
        "modality": "CT", "units": "HU", "contrast": "enhanced", "phase": "portal_venous",
    }
    for uid in ("1.2.1.11", "1.2.1.22"):
        assert rows[uid]["image_input"] == {
            "modality": "CT", "units": "HU", "contrast": "noncontrast",
        }
    assert rows["1.2.1.12"]["image_input"] == {
        "modality": "CT", "units": "HU", "contrast": "enhanced",
    }
    assert rows["1.2.1.14"]["image_input"] == {"modality": "PET", "units": "SUV"}


@pytest.mark.parametrize("spacing", ["0", ["1.0", "2.0"]])
def test_series_grid_returns_none_for_unusable_single_instance_spacing(
    tmp_path: Path, spacing: str | list[str],
) -> None:
    _series(tmp_path, 1, "CT", "Axial", PixelSpacing=[1, 1])
    assert series_grid([str(tmp_path / "1-0.dcm")]) is not None
    _series(tmp_path, 2, "CT", "Axial", PixelSpacing=[1, 1], SpacingBetweenSlices=spacing)
    assert series_grid([str(tmp_path / "2-0.dcm")]) is None


def test_fdg_names_and_conflicting_tracers(tmp_path: Path) -> None:
    code = Dataset()
    code.CodingSchemeDesignator, code.CodeValue = "SCT", "35321007"
    names = ("Fluorodeoxyglucose F^18^", "FDG-F18", "[18F]FDG", "Fludeoxyglucose F18")
    for number, name in enumerate((*names, "68Ga-PSMA", "non-FDG"), 1):
        agent = Dataset()
        agent.Radiopharmaceutical = name
        if number != 3:
            agent.RadiopharmaceuticalCodeSequence = [code]
        _series(tmp_path, number, "PT", "PET", Units="GML",
                RadiopharmaceuticalInformationSequence=[agent])
    rows = medmlx.list_dicom_series(tmp_path)
    for row in rows[:len(names)]:
        assert row["image_input"] == {"modality": "PET", "units": "SUV", "tracer": "FDG"}
    for row in rows[len(names):]:
        assert row["image_input"] is None and "Inconsistent PET tracer" in row["review"][0]

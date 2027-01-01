"""Contract, morphometry and cohort lifecycle tests for the measure workflow."""

from __future__ import annotations

import csv
import json
import math
import struct
from contextlib import nullcontext
from importlib import import_module
from pathlib import Path
from typing import Protocol, cast

import anyio
import nibabel as nib
import numpy as np
import pytest
from mcp import Client
from medmlx_core.errors import InvalidInputError
from numpy.typing import NDArray
from PIL import Image

import medmlx
from medmlx.payloads import JobPayload, JsonValue
from medmlx.server import build_server
from medmlx.workflows import compare_scans
from medmlx.workflows.measure import load_model, run
from medmlx.workflows.measure_geometry import load_canonical_volumes, measure_structures
from tests.conftest import add_distribution, tool_json


def _save_nifti(
    path: Path, data: NDArray[np.generic], affine: NDArray[np.float64], *, units: str = "mm",
) -> Path:
    image = nib.Nifti1Image(data, affine)
    image.header.set_xyzt_units(units)
    nib.save(image, path)
    return path


def test_measurement_rejects_flat_and_oversize_scaled_inputs(
    measure_site: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    flat = _save_nifti(tmp_path / "slice.nii", np.ones((10, 10), dtype=np.uint8), np.eye(4))
    with pytest.raises(InvalidInputError, match="3D"):
        run(mask_path=flat, preset="prostate", output_dir=tmp_path / "flat", preview=False)

    # Change just the NIfTI-1 dimensions and scale. A header check must not
    # allocate the 513 MiB implied by this scaled byte image.
    monkeypatch.setenv("MEDMLX_MAX_VOLUME_BYTES", "256M")
    scaled = _save_nifti(tmp_path / "scaled.nii", np.ones((2, 2, 2), dtype=np.uint8), np.eye(4))
    with scaled.open("r+b") as stream:
        stream.seek(42)
        stream.write(struct.pack("<3h", 512, 512, 513))
        stream.seek(112)
        stream.write(struct.pack("<f", 2))
    for path, reason in ((flat, "3D"), (scaled, "decoded volume")):
        check = medmlx.check_run(
            "measure", mask_path=str(path), preset="prostate", output_dir="out", preview=False,
        )
        assert check["run_ready"] is False and reason in str(check["reason"])


def test_measure_many_instances_in_one_mask(tmp_path: Path) -> None:
    data = np.arange(600, dtype=np.uint16).reshape(6, 10, 10)
    path = _save_nifti(tmp_path / "instances.nii", data, np.eye(4))
    rows = measure_structures(load_canonical_volumes(path))
    assert len(rows) == 599
    assert all(row["volume_mm3"] == 1 for row in rows)


def test_per_component_details_list_every_component(tmp_path: Path) -> None:
    # 150 isolated single-voxel foci of one label, more than the former 100-row cap.
    data = np.zeros((30, 30, 2), dtype=np.uint8)
    data[::2, ::2, 0] = 1
    assert np.count_nonzero(data) > 100
    path = _save_nifti(tmp_path / "foci.nii", data, np.eye(4))
    [row] = measure_structures(load_canonical_volumes(path), per_component=True)
    details = row["component_details"]
    assert row["components"] == np.count_nonzero(data)
    assert details is not None and len(details) == row["components"]
    assert [item["component_id"] for item in details] == list(range(1, len(details) + 1))


def test_geometry_exact_on_anisotropic_oblique_coplanar_and_meter_grids(tmp_path: Path) -> None:
    # Anisotropic LPS-flipped box (3x4x5 voxels at 2x3x4 mm) stored in meters.
    mask = np.zeros((10, 12, 10), dtype=np.uint8)
    mask[2:5, 3:7, 1:6] = 1
    scan = np.full(mask.shape, -1000.0, dtype=np.float32)
    roi_vals = np.arange(1, 61, dtype=np.float32).reshape(3, 4, 5)
    scan[2:5, 3:7, 1:6] = roi_vals
    lps_meters = np.diag([-0.002, -0.003, 0.004, 1.0])
    lps_meters[:3, 3] = [0.02, 0.036, -0.01]
    mask_path = _save_nifti(tmp_path / "lps_mask.nii.gz", mask, lps_meters, units="meter")
    scan_path = _save_nifti(tmp_path / "lps_scan.nii.gz", scan, lps_meters, units="meter")

    loaded = load_canonical_volumes(mask_path, image_path=scan_path)
    rows = measure_structures(loaded, label_names={1: "box"})
    assert len(rows) == 1
    row = rows[0]
    assert row["voxels"] == 60
    assert row["volume_mm3"] == pytest.approx(60 * 24.0, abs=1e-3)
    assert row["volume_ml"] == pytest.approx(1.44, abs=1e-3)
    assert row["extent_rl_mm"] == pytest.approx(6.0, abs=1e-3)
    assert row["extent_ap_mm"] == pytest.approx(12.0, abs=1e-3)
    assert row["extent_si_mm"] == pytest.approx(20.0, abs=1e-3)
    assert row["equivalent_diameter_mm"] == pytest.approx(
        2.0 * (3.0 * 1440.0 / (4.0 * math.pi)) ** (1.0 / 3.0), abs=1e-3
    )
    # Center-to-center spans: dx*(3-1)=4, dy*(4-1)=9, dz*(5-1)=16.
    assert row["axial_longest_diameter_mm"] == pytest.approx(math.hypot(4.0, 9.0), abs=1e-3)
    assert row["max_3d_diameter_mm"] == pytest.approx(math.sqrt(16.0 + 81.0 + 256.0), abs=1e-3)
    assert row["max_axial_area_cm2"] == pytest.approx(12 * 6.0 / 100.0, abs=1e-3)
    assert row["components"] == 1
    intensity = row["intensity"]
    assert intensity is not None
    assert intensity["mean"] == pytest.approx(float(roi_vals.mean()), abs=1e-3)
    assert intensity["median"] == pytest.approx(float(np.median(roi_vals)), abs=1e-3)
    assert intensity["min"] == pytest.approx(1.0)
    assert intensity["max"] == pytest.approx(60.0)

    # Oblique 30-degree rotated ellipse: in-plane long and perpendicular short diameters
    # must remain invariant under rigid rotation of the grid affine.
    grid_shape = (41, 41, 11)
    ii, jj, kk = np.indices(grid_shape)
    ellipse = (((ii - 20) / 10.0) ** 2 + ((jj - 20) / 5.0) ** 2 + ((kk - 5) / 3.0) ** 2) <= 1.0
    ellipse_u8 = ellipse.astype(np.uint8)
    theta = math.radians(30.0)
    c, s = math.cos(theta), math.sin(theta)
    rot_affine = np.array([
        [2.0 * c, -2.0 * s, 0.0, -40.0],
        [2.0 * s, 2.0 * c, 0.0, -40.0],
        [0.0, 0.0, 3.0, -15.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    ortho_affine = np.diag([2.0, 2.0, 3.0, 1.0])
    m_ortho = measure_structures(
        load_canonical_volumes(_save_nifti(tmp_path / "ortho.nii.gz", ellipse_u8, ortho_affine))
    )[0]
    m_rot = measure_structures(
        load_canonical_volumes(_save_nifti(tmp_path / "rot.nii.gz", ellipse_u8, rot_affine))
    )[0]
    assert m_rot["volume_ml"] == pytest.approx(m_ortho["volume_ml"], abs=1e-3)
    assert m_rot["axial_longest_diameter_mm"] == pytest.approx(40.0, abs=1e-3)
    assert m_rot["axial_short_diameter_mm"] == pytest.approx(20.0, abs=1e-3)
    assert m_rot["max_3d_diameter_mm"] == pytest.approx(m_ortho["max_3d_diameter_mm"], abs=1e-3)

    # Oblique 30-degree tilt about Y on a single 1 mm slice: ABC/2 C must remain 1.0 mm.
    slab = np.zeros((105, 15, 3), dtype=np.uint8)
    slab[2:103, 2:13, 1] = 1
    ry = np.array([
        [c, 0.0, s, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [-s, 0.0, c, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    m_slab = measure_structures(
        load_canonical_volumes(_save_nifti(tmp_path / "tilt.nii.gz", slab, ry))
    )[0]
    assert m_slab["abc2"]["c_mm"] == pytest.approx(1.0, abs=1e-3)

    # Coplanar single-slice ROI (triggers 3D QhullError fallback) and single-voxel ROI.
    degenerate = np.zeros((10, 10, 4), dtype=np.uint8)
    degenerate[2:6, 3:6, 2] = 1  # single slice: spans 3x2 centers -> hypot(6, 4)
    degenerate[8, 8, 1] = 2  # single voxel
    deg_rows = measure_structures(
        load_canonical_volumes(_save_nifti(tmp_path / "deg.nii.gz", degenerate, ortho_affine))
    )
    assert deg_rows[0]["max_3d_diameter_mm"] == pytest.approx(math.hypot(6.0, 4.0), abs=1e-3)
    assert deg_rows[1]["volume_ml"] == pytest.approx(12.0 / 1000.0, abs=1e-3)
    assert deg_rows[1]["axial_longest_diameter_mm"] == 0.0
    assert deg_rows[1]["max_3d_diameter_mm"] == 0.0
    assert deg_rows[1]["extent_si_mm"] == pytest.approx(3.0, abs=1e-3)

    # Mismatched scan grid is rejected.
    shifted = _save_nifti(
        tmp_path / "shifted.nii.gz", scan, np.diag([2.0, 3.0, 4.0, 1.0]), units="mm",
    )
    with pytest.raises(InvalidInputError, match=r"affine|grid"):
        load_canonical_volumes(mask_path, image_path=shifted)


def test_measure_requires_orientation_and_accepts_header_rounding(tmp_path: Path) -> None:
    data = np.ones((12, 10, 8), dtype=np.uint8)
    uncoded = tmp_path / "uncoded.nii"
    nib.save(nib.Nifti1Image(data, None), uncoded)
    with pytest.raises(InvalidInputError, match="No coded NIfTI"):
        run(mask_path=uncoded, output_dir=tmp_path / "out", preview=False)

    mask = _save_nifti(tmp_path / "mask.nii", data, np.eye(4))
    rounded = np.eye(4)
    rounded[1, 0] = 0.00004
    stored = np.arange(data.size, dtype=np.int16).reshape(data.shape)
    scan = nib.Nifti1Image(stored, rounded)
    scan.header["scl_inter"] = -1024.0
    scan.header["scl_slope"] = 2.0
    nib.save(scan, tmp_path / "ct.nii")
    loaded = load_canonical_volumes(mask, image_path=tmp_path / "ct.nii")
    assert loaded.scan_data is not None and loaded.scan_data.dtype == np.float32
    np.testing.assert_array_equal(loaded.scan_data, 2 * stored - 1024)


def test_clinical_presets_and_derived_indices(tmp_path: Path) -> None:
    affine = np.diag([2.0, 2.0, 2.0, 1.0])  # 8 mm^3 = 0.008 mL per voxel

    # 1. Prostate: dual-zone union (PZ + TZ) + PSA density, and unnamed binary mask fallback.
    prostate = np.zeros((20, 20, 20), dtype=np.uint8)
    prostate[5:10, 6:11, 5:10] = 1  # 125 voxels = 1.0 mL
    prostate[10:15, 6:11, 5:10] = 2  # 125 voxels = 1.0 mL -> combined 10x5x5 voxels = 2.0 mL
    p_path = _save_nifti(tmp_path / "prostate.nii.gz", prostate, affine)
    p_res = run(
        mask_path=p_path,
        preset="prostate",
        labels={"1": "prostate peripheral zone", "2": "prostate transition zone"},
        psa=6.5,
        preview=False,
        output_dir=tmp_path / "out-prostate",
    )
    p_summary = cast(dict[str, JsonValue], cast(dict[str, object], p_res["details"])["summary"])
    assert p_summary["prostate_volume_ml"] == pytest.approx(2.0, abs=1e-3)
    assert p_summary["peripheral_zone_ml"] == pytest.approx(1.0, abs=1e-3)
    assert p_summary["transition_zone_ml"] == pytest.approx(1.0, abs=1e-3)
    assert p_summary["extent_rl_mm"] == pytest.approx(20.0, abs=1e-3)
    assert p_summary["psa_density_ng_ml2"] == pytest.approx(3.25, abs=1e-4)

    binary_prostate = _save_nifti(
        tmp_path / "bin_p.nii.gz", (prostate > 0).astype(np.uint8), affine,
    )
    bin_res = run(
        mask_path=binary_prostate, preset="prostate", psa=4.0, preview=False,
        output_dir=tmp_path / "out-prostate-bin",
    )
    bin_summary = cast(dict[str, JsonValue], cast(dict[str, object], bin_res["details"])["summary"])
    assert bin_summary["prostate_volume_ml"] == pytest.approx(2.0, abs=1e-3)
    assert bin_summary["psa_density_ng_ml2"] == pytest.approx(2.0, abs=1e-4)

    # PZ/TZ shorthand zone names and sub-0.0005 mL exact PSA density precision.
    pz_res = run(
        mask_path=p_path,
        preset="prostate",
        labels={"1": "PZ", "2": "TZ"},
        psa=5.0,
        preview=False,
        output_dir=tmp_path / "out-prostate-pztz",
    )
    pz_summary = cast(dict[str, JsonValue], cast(dict[str, object], pz_res["details"])["summary"])
    assert pz_summary["prostate_volume_ml"] == pytest.approx(2.0, abs=1e-3)
    assert pz_summary["psa_density_ng_ml2"] == pytest.approx(2.5, abs=1e-4)

    run(
        mask_path=p_path, preset="prostate", labels={"1": "PZ", "2": "central gland"},
        preview=False, output_dir=tmp_path / "central",
    )
    central = json.loads((tmp_path / "central/measurements.json").read_text())["summary"]
    assert central["central_gland_ml"] == central["peripheral_zone_ml"] == 1.0
    assert central["transition_zone_ml"] is None
    assert "transition n/a" in (tmp_path / "central/report.txt").read_text()

    tiny_mask = np.zeros((4, 4, 4), dtype=np.uint8)
    tiny_mask[1, 1, 1] = 1  # 0.5 mm^3 = 0.000125 mL (rounds to 0.0 at 3 decimals)
    tiny_path = _save_nifti(
        tmp_path / "tiny_p.nii.gz", tiny_mask, np.diag([0.5, 0.5, 0.5, 1.0]),
    )
    tiny_res = run(
        mask_path=tiny_path, preset="prostate", psa=1.0, preview=False,
        output_dir=tmp_path / "out-prostate-tiny",
    )
    tiny_summary = cast(
        dict[str, JsonValue], cast(dict[str, object], tiny_res["details"])["summary"],
    )
    assert tiny_summary["psa_density_ng_ml2"] == pytest.approx(8000.0, abs=1e-2)

    # 2. Kidneys: bilateral parenchyma + cysts + height-adjusted TKV.
    kidneys = np.zeros((30, 20, 20), dtype=np.uint8)
    kidneys[20:25, 5:10, 5:10] = 2  # right kidney: 125 vox = 1.0 mL
    kidneys[25:27, 5:10, 5:10] = 24  # right cyst: 50 vox = 0.4 mL
    kidneys[3:8, 5:10, 5:10] = 3  # left kidney: 125 vox = 1.0 mL
    kidneys[8:10, 5:10, 5:10] = 23  # left cyst: 50 vox = 0.4 mL -> TKV = 2.8 mL
    k_path = _save_nifti(tmp_path / "kidneys.nii.gz", kidneys, affine)
    k_res = run(
        mask_path=k_path,
        preset="kidneys",
        labels={
            "2": "kidney_right", "3": "kidney_left",
            "23": "kidney_cyst_left", "24": "kidney_cyst_right",
        },
        height_cm=175.0,
        preview=False,
        output_dir=tmp_path / "out-kidneys",
    )
    k_summary = cast(dict[str, JsonValue], cast(dict[str, object], k_res["details"])["summary"])
    assert k_summary["right_kidney_ml"] == pytest.approx(1.4, abs=1e-3)
    assert k_summary["left_kidney_ml"] == pytest.approx(1.4, abs=1e-3)
    assert k_summary["total_kidney_volume_ml"] == pytest.approx(2.8, abs=1e-3)
    assert k_summary["total_cyst_volume_ml"] == pytest.approx(0.8, abs=1e-3)
    assert k_summary["height_adjusted_tkv_ml_per_m"] == pytest.approx(2.8 / 1.75, abs=1e-2)

    with pytest.raises(InvalidInputError, match="model_id or labels"):
        run(mask_path=k_path, preset="kidneys", preview=False, output_dir=tmp_path / "out-k-bad")
    # Partially named mask must not silently drop unidentified kidneys.
    with pytest.raises(InvalidInputError, match="model_id or labels"):
        run(
            mask_path=k_path, preset="kidneys", labels={"2": "kidney_right"}, preview=False,
            output_dir=tmp_path / "out-k-partial",
        )

    # 3. Hemorrhage: two separate foci (ABC/2 summed per focus), >100 foci uncapped, and empty.
    bleed = np.zeros((30, 30, 12), dtype=np.uint8)
    bleed[2:7, 2:7, 2:6] = 1  # 5x5x4 = 100 vox = 0.8 mL; center diag=hypot(8,8), perp=hypot(8,8)
    bleed[20:23, 20:23, 2:5] = 1  # 3x3x3 = 27 vox = 0.216 mL
    b_path = _save_nifti(tmp_path / "bleed.nii.gz", bleed, affine)
    b_res = run(
        mask_path=b_path, preset="hemorrhage", preview=False, output_dir=tmp_path / "out-bleed",
    )
    b_summary = cast(dict[str, JsonValue], cast(dict[str, object], b_res["details"])["summary"])
    assert b_summary["hemorrhage_volume_ml"] == pytest.approx(1.016, abs=1e-3)
    assert b_summary["foci_count"] == 2
    assert b_summary["largest_focus_ml"] == pytest.approx(0.8, abs=1e-3)
    # Focus 1: A=8*sqrt(2), B=8*sqrt(2), C=8 -> A*B*C/2000 = 128*8/2000 = 0.512 mL.
    # Focus 2: A=4*sqrt(2), B=4*sqrt(2), C=6 -> 32*6/2000 = 0.096 mL. Total = 0.608 mL.
    assert b_summary["abc2_volume_ml"] == pytest.approx(0.608, abs=1e-3)
    b_report = Path(cast(dict[str, str], b_res["outputs"])["report"]).read_text(encoding="utf-8")
    assert "sum of 2 foci" in b_report

    # 101 separated 3x3x1 foci (each A=B=2*sqrt(2), C=1 -> ABC/2 = 0.004 mL; total = 0.404 mL).
    many = np.zeros((44, 44, 3), dtype=np.uint8)
    placed = 0
    for gx in range(11):
        for gy in range(11):
            if placed == 101:
                break
            many[gx * 4 : gx * 4 + 3, gy * 4 : gy * 4 + 3, 1] = 1
            placed += 1
    many_path = _save_nifti(tmp_path / "many.nii.gz", many, np.eye(4))
    many_res = run(
        mask_path=many_path, preset="hemorrhage", preview=False, output_dir=tmp_path / "out-many",
    )
    many_summary = cast(
        dict[str, JsonValue], cast(dict[str, object], many_res["details"])["summary"],
    )
    assert many_summary["foci_count"] == 101
    many_json = json.loads(
        Path(cast(dict[str, str], many_res["outputs"])["measurements"]).read_text(encoding="utf-8")
    )
    assert not many_json["provenance"]["providers"]
    assert many_summary["abc2_volume_ml"] == pytest.approx(101 * 0.004, abs=1e-3)

    empty_path = _save_nifti(tmp_path / "empty.nii.gz", np.zeros((8, 8, 4), dtype=np.uint8), affine)
    empty_res = run(
        mask_path=empty_path, preset="hemorrhage", preview=False, output_dir=tmp_path / "out-empty",
    )
    e_summary = cast(dict[str, JsonValue], cast(dict[str, object], empty_res["details"])["summary"])
    assert e_summary["hemorrhage_volume_ml"] == 0.0
    assert e_summary["foci_count"] == 0

    # 4. Effusion: bilateral off-center lungs straddling center use lung midline;
    # unilateral lung falls back to image center instead of bisecting that lung.
    eff = np.zeros((40, 20, 10), dtype=np.uint8)
    eff[14:36, 5:15, 2:8] = 1  # lungs i=14..35 straddle center 19.5 -> midline i=24.5
    eff[18:22, 6:10, 2:6] = 2  # left pleural effusion (i < 24.5): 4*4*4 = 64 vox = 0.512 mL
    eff[28:33, 6:10, 2:6] = 2  # right pleural effusion (i >= 24.5): 5*4*4 = 80 vox = 0.640 mL
    eff[23:26, 12:14, 3:5] = 3  # pericardial effusion: 3*2*2 = 12 vox = 0.096 mL
    eff_path = _save_nifti(tmp_path / "eff.nii.gz", eff, affine)
    eff_res = run(
        mask_path=eff_path,
        preset="effusion",
        labels={"1": "lung_pleural", "2": "pleural_effusion", "3": "pericardial_effusion"},
        preview=False,
        output_dir=tmp_path / "out-eff",
    )
    eff_summary = cast(
        dict[str, JsonValue], cast(dict[str, object], eff_res["details"])["summary"],
    )
    assert eff_summary["midline_source"] == "lungs"
    assert eff_summary["right_pleural_effusion_ml"] == pytest.approx(0.64, abs=1e-3)
    assert eff_summary["left_pleural_effusion_ml"] == pytest.approx(0.512, abs=1e-3)
    assert eff_summary["pleural_effusion_total_ml"] == pytest.approx(1.152, abs=1e-3)
    assert eff_summary["pericardial_effusion_ml"] == pytest.approx(0.096, abs=1e-3)

    unilateral = np.zeros((40, 20, 10), dtype=np.uint8)
    unilateral[24:36, 5:15, 2:8] = 1  # right lung only (> center 19.5)
    unilateral[21:24, 6:10, 2:6] = 2  # medial right effusion (> center 19.5, left of lung midpoint)
    uni_path = _save_nifti(tmp_path / "uni_eff.nii.gz", unilateral, affine)
    uni_res = run(
        mask_path=uni_path,
        preset="effusion",
        labels={"1": "lung_pleural", "2": "pleural_effusion"},
        preview=False,
        output_dir=tmp_path / "out-uni-eff",
    )
    uni_summary = cast(
        dict[str, JsonValue], cast(dict[str, object], uni_res["details"])["summary"],
    )
    assert uni_summary["midline_source"] == "image_center"
    assert uni_summary["right_pleural_effusion_ml"] == pytest.approx(48 * 0.008, abs=1e-3)
    assert uni_summary["left_pleural_effusion_ml"] == 0.0

    # Fluid fills most of the right chest. The remaining lung span is left of center.
    eff = np.zeros((40, 20, 10), dtype=np.uint8)
    eff[2:18, 2:16, 2:8] = eff[22:26, 2:16, 2:8] = 1
    eff[26:38, 2:16, 2:8] = eff[14:18, 2:5, 2:8] = 2
    run(
        mask_path=_save_nifti(tmp_path / "collapsed.nii", eff, affine), preset="effusion",
        labels={"1": "lung", "2": "pleural_effusion"}, preview=False,
        output_dir=tmp_path / "collapsed",
    )
    fluid = json.loads((tmp_path / "collapsed/measurements.json").read_text())["summary"]
    assert fluid["right_pleural_effusion_ml"] == pytest.approx(12 * 14 * 6 * 0.008)
    assert fluid["left_pleural_effusion_ml"] == pytest.approx(4 * 3 * 6 * 0.008)

    # 5. Spleen (including multi-label union) and 6. Liver (excludes unrelated organ tumors).
    spleen_res = run(
        mask_path=p_path,
        preset="spleen",
        labels={"1": "spleen_upper", "2": "spleen_lower"},
        preview=False,
        output_dir=tmp_path / "out-spleen",
    )
    sp_summary = cast(
        dict[str, JsonValue], cast(dict[str, object], spleen_res["details"])["summary"],
    )
    assert sp_summary["spleen_volume_ml"] == pytest.approx(2.0, abs=1e-3)
    assert sp_summary["craniocaudal_length_mm"] == pytest.approx(10.0, abs=1e-3)
    # Length 10 mm times the axial diagonal (voxel centers 18 x 8 mm apart) and its
    # perpendicular width 18 * 8 * 2 / diagonal, so width x thickness = 2 * 18 * 8 mm^2.
    expected_index = 10.0 * 2.0 * 18.0 * 8.0 / 1000.0
    assert sp_summary["splenic_index_cm3"] == pytest.approx(expected_index, abs=1e-2)

    liver_res = run(
        mask_path=p_path,
        preset="liver",
        labels={"1": "liver", "2": "cancer"},
        preview=False,
        output_dir=tmp_path / "out-liver",
    )
    lv_summary = cast(
        dict[str, JsonValue], cast(dict[str, object], liver_res["details"])["summary"],
    )
    assert lv_summary["liver_volume_ml"] == pytest.approx(2.0, abs=1e-3)
    assert lv_summary["liver_parenchyma_ml"] == pytest.approx(1.0, abs=1e-3)
    assert lv_summary["lesion_volume_ml"] == pytest.approx(1.0, abs=1e-3)
    assert lv_summary["tumor_burden_percent"] == pytest.approx(50.0, abs=1e-2)

    unrelated = run(
        mask_path=p_path,
        preset="liver",
        labels={"1": "liver", "2": "kidney_tumor"},
        preview=False,
        output_dir=tmp_path / "out-liver-only",
    )
    u_summary = cast(
        dict[str, JsonValue], cast(dict[str, object], unrelated["details"])["summary"],
    )
    assert u_summary["liver_volume_ml"] == pytest.approx(1.0, abs=1e-3)
    assert "lesion_volume_ml" not in u_summary


_FAKE_SEG_MODELS = '''
import types
from pathlib import Path
import nibabel as nib
import numpy as np

load_count = 0
close_count = 0

def _write_mask(image_path, output_dir, classes=None, mode="standard"):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    src = nib.load(image_path)
    data = np.zeros(src.shape, dtype=np.uint8)
    data[2:6, 2:6, 1:5] = 1
    data[10:12, 10:12, 1:3] = 2
    if classes is not None:
        keep = set(classes)
        if "spleen" not in keep:
            data[data == 1] = 0
        if "liver" not in keep:
            data[data == 2] = 0
    mask_file = out / "mask.nii.gz"
    nib.save(nib.Nifti1Image(data, src.affine, src.header), mask_file)
    labels = [{"value": 1, "name": "spleen"}, {"value": 2, "name": "liver"}]
    if classes is not None:
        labels = [row for row in labels if row["name"] in classes]
    return {
        "outputs": {"mask": str(mask_file)},
        "artifacts": {
            "mask": {
                "kind": "label_map",
                "coordinate_space": "image_physical",
                "grid_of": "image_path",
                "labels": labels,
            }
        },
        "details": {"mode": mode},
    }

def _seg_run(*, image_path, output_dir, weights_path=None, classes=None, mode="standard"):
    return _write_mask(image_path, output_dir, classes=classes, mode=mode)

class _LoadedSeg:
    def run(self, *, image_path, output_dir, classes=None, mode="standard"):
        return _write_mask(image_path, output_dir, classes=classes, mode=mode)
    def close(self):
        global close_count
        close_count += 1

def _seg_load(*, weights_path=None):
    global load_count
    load_count += 1
    return _LoadedSeg()

def _dual_run(*, image_paths, output_dir):
    res = _write_mask(image_paths["t2"], output_dir)
    res["artifacts"]["mask"]["grid_of"] = "image_paths.t2"
    res["artifacts"]["mask"]["labels"] = [
        {"value": 1, "name": "prostate peripheral zone"},
        {"value": 2, "name": "prostate transition zone"},
    ]
    return res

fake_seg = types.SimpleNamespace(run=_seg_run, load_model=_seg_load)
fake_dual = types.SimpleNamespace(run=_dual_run)

FAKE_SEG = {
    "id": "fake-seg",
    "label": "Fake Segmenter",
    "task": "segmentation",
    "run": "fakemlx:fake_seg.run",
    "cohort": "fakemlx:fake_seg.load_model",
    "requires_weights": False,
    "labels": {"1": "spleen", "2": "liver"},
}
FAKE_DUAL = {
    "id": "fake-dual",
    "label": "Fake Dual Channel",
    "task": "segmentation",
    "run": "fakemlx:fake_dual.run",
    "requires_weights": False,
    "labels": {"1": "prostate peripheral zone", "2": "prostate transition zone"},
}
'''


@pytest.fixture
def measure_site(model_site: Path) -> Path:
    module = model_site / "fakemlx" / "__init__.py"
    module.write_text(module.read_text() + _FAKE_SEG_MODELS)
    add_distribution(
        model_site,
        "fake-seg-mlx",
        "[medmlx.models]\n"
        "fake-seg = fakemlx:FAKE_SEG\n"
        "fake-dual = fakemlx:FAKE_DUAL\n",
    )
    return model_site


def test_measure_registered_grid_uses_aligned_image_and_keeps_original_source(
    measure_site: Path, tmp_path: Path,
) -> None:
    module = measure_site / "fakemlx" / "__init__.py"
    with module.open("a") as stream:
        stream.write("""
def registered(*, image_path, output_dir):
    aligned = Path(output_dir) / "aligned.nii.gz"
    aligned.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.full((16, 16, 8), 75, np.float32), np.eye(4)), aligned)
    result = _write_mask(aligned, output_dir)
    raw = Path(output_dir) / "native.nii"
    nib.save(nib.load(result["outputs"]["mask"]), raw)
    result["outputs"]["mask"] = str(raw)
    del result["artifacts"]["mask"]["grid_of"]
    result["outputs"]["aligned"] = str(aligned)
    result["artifacts"]["aligned"] = {
        "kind": "registered_image", "coordinate_space": "image_physical",
    }
    return result

fake_seg.run = registered
_LoadedSeg.run = staticmethod(registered)
""")
    source = _save_nifti(
        tmp_path / "source.nii.gz", np.ones((8, 8, 4), dtype=np.float32), np.diag([2., 2., 2., 1.]),
    )
    out = tmp_path / "registered"
    run(image_path=source, model_id="fake-seg", output_dir=out, preview=False)
    report = json.loads((out / "measurements.json").read_text())
    assert report["structures"][0]["intensity"]["mean"] == 75
    assert report["source"]["registered_image"] == "aligned"
    assert Path(report["source"]["image_path"]) == source.resolve()
    assert "_seg/" not in json.dumps(report)

    paired = tmp_path / "paired"
    result = compare_scans.run(
        baseline_path=source, followup_path=source, model_id="fake-seg",
        output_dir=paired, preview=False,
    )
    artifacts = cast(dict[str, dict[str, object]], result["artifacts"])
    for time in ("baseline", "followup"):
        assert not artifacts[f"{time}_mask"].get("grid_of")
        mask = nib.load(paired / f"{time}_mask.nii")
        assert isinstance(mask, nib.Nifti1Image) and mask.shape == (16, 16, 8)
    comparison = json.loads((paired / "comparison.json").read_text())
    assert comparison["mask_grids"]["baseline"]["affine_mm"] == np.eye(4).tolist()
    with pytest.raises(InvalidInputError, match="grid"):
        compare_scans.run(
            baseline_path=source, followup_path=source, model_id="fake-seg",
            output_dir=tmp_path / "lesions", lesions="liver", modality="mri", preview=False,
        )


def test_volume_exchange_reuses_images_and_checks_grid(
    measure_site: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preview and measurements should use the same admitted scan and label data."""
    source = _save_nifti(
        tmp_path / "scan.nii.gz", np.ones((16, 16, 8), dtype=np.float32), np.eye(4),
    )
    destination = tmp_path / "measurement"
    reference = run(image_path=source, model_id="fake-seg", output_dir=destination)
    # Keep the path recorded in the report identical for both executions.
    reference_files = {
        role: Path(cast(dict[str, str], reference["outputs"])[role]).read_bytes()
        for role in ("measurements", "measurements_table", "report", "preview")
    }
    destination.rename(tmp_path / "reference")
    volumes: dict[Path, nib.Nifti1Image] = {}
    reads: list[Path] = []
    original_load, original_save = nib.load, nib.save
    misalign = False

    def load(path: Path) -> nib.Nifti1Image:
        reads.append(Path(path))
        image = cast(nib.Nifti1Image, original_load(path))
        volumes[Path(path).resolve()] = image
        return image

    def save(image: nib.Nifti1Image, path: Path) -> None:
        original_save(image, path)
        if misalign:
            assert image.affine is not None
            image.affine[0, 3] += 2.0
        volumes[path.resolve()] = image

    monkeypatch.setattr(nib, "load", load)
    monkeypatch.setattr(nib, "save", save)
    monkeypatch.setattr(
        import_module("fakemlx"), "capture_volumes", lambda: nullcontext(volumes), raising=False,
    )
    result = run(image_path=source, model_id="fake-seg", output_dir=destination)
    # Admission opens only the header. The provider loads the scan once, and both
    # quantitative measurements and the preview reuse the provider volumes.
    assert reads == [source, source]
    for role, expected in reference_files.items():
        memory = Path(cast(dict[str, str], result["outputs"])[role])
        assert memory.read_bytes() == expected
    # A provider that shares just one volume still has a usable published scan.
    volumes.clear()
    reads.clear()
    monkeypatch.setattr(nib, "load", original_load)
    partial = run(image_path=source, model_id="fake-seg", output_dir=tmp_path / "partial")
    assert len(volumes) == 1
    assert partial["details"] == reference["details"]
    misalign = True
    with pytest.raises(InvalidInputError, match="affine"):
        run(image_path=source, model_id="fake-seg", output_dir=tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_segment_and_measure_outputs_csv_safety_multichannel_and_preview(
    measure_site: Path, tmp_path: Path,
) -> None:
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    scan_data = np.full((16, 16, 8), -800.0, dtype=np.float32)
    scan_data[2:6, 2:6, 1:5] = 45.0
    scan_data[10:12, 10:12, 1:3] = 60.0
    ct = _save_nifti(tmp_path / "ct.nii.gz", scan_data, affine)

    out = tmp_path / "measured"
    result = run(
        image_path=ct,
        model_id="fake-seg",
        classes="spleen",
        mode="fast",
        case_id="=SUM(A1)",
        per_component=True,
        preview=True,
        output_dir=out,
    )
    outputs = cast(dict[str, str], result["outputs"])
    assert set(outputs) == {"mask", "measurements", "measurements_table", "report", "preview"}
    assert not (out / "_seg").exists()

    payload = json.loads(Path(outputs["measurements"]).read_text(encoding="utf-8"))
    assert payload["case_id"] == "=SUM(A1)"
    history = payload["provenance"]
    assert history == cast(dict[str, object], result["details"])["provenance"]
    assert history["providers"]["fake-seg"]["parameters"]["classes"] == ["spleen"]
    assert history["providers"]["fake-seg"]["parameters"]["mode"] == "fast"
    assert history["transformations"]["affine_mm"] == affine.tolist()
    assert str(tmp_path) not in json.dumps(history)
    assert payload["source"]["mode"] == "segment_and_measure"
    assert len(payload["structures"]) == 1
    spleen = payload["structures"][0]
    assert spleen["name"] == "spleen"
    assert spleen["volume_ml"] == pytest.approx(64 * 0.008, abs=1e-3)
    assert spleen["intensity"]["mean"] == pytest.approx(45.0, abs=1e-3)
    assert len(spleen["component_details"]) == 1

    with Path(outputs["measurements_table"]).open(newline="", encoding="utf-8") as stream:
        csv_rows = list(csv.DictReader(stream))
    assert len(csv_rows) == 1
    assert csv_rows[0]["case_id"] == "'=SUM(A1)"
    assert csv_rows[0]["structure"] == "spleen"
    assert float(csv_rows[0]["intensity_mean"]) == pytest.approx(45.0)

    with Image.open(outputs["preview"]) as rendered:
        assert rendered.format == "PNG"

    # Existing output_dir is never replaced.
    with pytest.raises(FileExistsError):
        run(image_path=ct, model_id="fake-seg", output_dir=out)

    # Multi-channel image_paths picks grid_of channel for ROI intensity stats.
    adc = _save_nifti(
        tmp_path / "adc.nii.gz", np.full((16, 16, 8), 999.0, dtype=np.float32), affine,
    )
    dual_res = run(
        image_paths={"t2": ct, "adc": adc},
        preset="prostate",
        model_id="fake-dual",
        psa=5.0,
        preview=False,
        output_dir=tmp_path / "dual-out",
    )
    dual_json = json.loads(
        Path(cast(dict[str, str], dual_res["outputs"])["measurements"]).read_text(encoding="utf-8")
    )
    assert dual_json["structures"][0]["intensity"]["mean"] == pytest.approx(45.0)
    assert dual_json["summary"]["prostate_volume_ml"] == pytest.approx((64 + 8) * 0.008, abs=1e-3)


def test_preset_previews_match_for_integer_and_float_scans(
    measure_site: Path, tmp_path: Path,
) -> None:
    previews: list[bytes] = []
    for dtype in (np.float32, np.int16):
        scan = np.full((16, 16, 8), -800, dtype=dtype)
        scan[2:6, 2:6, 1:5] = 45
        ct = _save_nifti(tmp_path / f"{dtype.__name__}.nii.gz", scan, np.eye(4))
        result = run(
            image_path=ct, preset="spleen", model_id="fake-seg", preview=True,
            output_dir=tmp_path / f"{dtype.__name__}-out",
        )
        previews.append(Path(cast(dict[str, str], result["outputs"])["preview"]).read_bytes())
    assert previews[0] == previews[1]


class _FakeCounts(Protocol):
    load_count: int
    close_count: int


def test_cohort_session_reuses_loaded_model_and_exports_csv(
    measure_site: Path, tmp_path: Path,
) -> None:
    import importlib

    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    scan_a = _save_nifti(tmp_path / "a.nii.gz", np.zeros((16, 16, 8), dtype=np.float32), affine)
    scan_b = _save_nifti(tmp_path / "b.nii.gz", np.zeros((16, 16, 8), dtype=np.float32), affine)

    fake_mod = cast(_FakeCounts, importlib.import_module("fakemlx"))
    before_loads = fake_mod.load_count
    before_closes = fake_mod.close_count
    with load_model(model_id="fake-seg") as session:
        session.run(image_path=scan_a, preset="spleen", preview=False, output_dir=tmp_path / "s1")
        session.run(image_path=scan_b, preset="spleen", preview=False, output_dir=tmp_path / "s2")
        with pytest.raises(ValueError, match="cannot switch"):
            session.run(
                image_path=scan_b, model_id="fake-dual", preview=False, output_dir=tmp_path / "s3",
            )
    assert fake_mod.load_count == before_loads + 1
    assert fake_mod.close_count == before_closes + 1

    # End-to-end supervised cohort through medmlx.start_cohort exports clinical summary CSV columns.
    cohort_csv = tmp_path / "cohort.csv"
    with medmlx.start_cohort(
        "measure",
        preparation={"model_id": "fake-seg"},
        cases=[
            {
                "case_id": "case-a",
                "image_path": str(scan_a),
                "preset": "spleen",
                "preview": False,
                "output_dir": str(tmp_path / "c1"),
            },
            {
                "case_id": "case-b",
                "image_path": str(scan_b),
                "preset": "spleen",
                "preview": False,
                "output_dir": str(tmp_path / "c2"),
            },
        ],
        csv_path=cohort_csv,
        root=tmp_path,
    ) as cohort:
        finished = cohort.wait()
    assert [case.ok for case in finished.cases] == [True, True]
    for case, expected in zip(finished.cases, ("case-a", "case-b"), strict=True):
        assert case.case_id == expected
        document = json.loads(Path(case.outputs["measurements"]).read_text())
        assert document["case_id"] == expected
        assert document["provenance"]["providers"]["fake-seg"]["version"]
        with Path(case.outputs["measurements_table"]).open(newline="") as stream:
            assert {row["case_id"] for row in csv.DictReader(stream)} == {expected}
        assert Path(case.outputs["report"]).read_text().startswith(f"Case: {expected}")
    with cohort_csv.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["case_id"] for row in rows] == ["case-a", "case-b"]
    assert float(rows[0]["details.summary.spleen_volume_ml"]) == pytest.approx(64 * 0.008, abs=1e-3)


def test_check_run_validation_and_restricted_mcp(
    measure_site: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    mask = np.zeros((10, 10, 6), dtype=np.uint8)
    mask[2:5, 2:5, 1:4] = 1
    _save_nifti(tmp_path / "mask.nii.gz", mask, affine)
    _save_nifti(tmp_path / "scan.nii.gz", np.ones((10, 10, 6), dtype=np.float32) * 30.0, affine)

    ok_check = medmlx.check_run(
        "measure",
        mask_path="mask.nii.gz",
        image_path="scan.nii.gz",
        preset="prostate",
        psa=4.0,
        output_dir="out",
        root=tmp_path,
    )
    assert ok_check["arguments_valid"] is True
    assert ok_check["run_ready"] is True
    assert not ok_check["weights"]["required"]

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setenv("MEDMLX_ASSET_CACHE", str(tmp_path / "empty-cache"))
    cases: list[tuple[dict[str, JsonValue], str, dict[str, JsonValue]]] = [
        ({"preset": "spleen"}, "totalsegmentator", {"model_part": "organs"}),
        ({"preset": "liver", "model_id": "nnunet-liver"}, "nnunet-liver", {}),
    ]
    for options, target, model_options in cases:
        segmented = medmlx.check_run(
            "measure", root=tmp_path, image_path="scan.nii.gz", output_dir="o", **options,
        )
        direct = medmlx.check_run(
            target, root=tmp_path, image_path="scan.nii.gz", output_dir="o", **model_options,
        )
        assert segmented["weights"] == direct["weights"]
        assert segmented["weights"]["required"]
        assert segmented["weights"]["source"] == "download"
        assert segmented["run_ready"] is None
    local = medmlx.check_run(
        "measure", root=tmp_path, image_path="scan.nii.gz", output_dir="o", preset="liver",
        weights_path=".",
    )
    assert local["weights"]["source"] == "argument"
    assert local["weights"]["path"] == str(tmp_path)

    bad_cases: list[tuple[dict[str, JsonValue], str]] = [
        ({"mask_path": "mask.nii.gz", "preset": "spleen", "psa": 4.0, "output_dir": "o"}, "psa"),
        (
            {"mask_path": "mask.nii.gz", "preset": "kidneys", "height_cm": 1.75, "output_dir": "o"},
            "height_cm",
        ),
        (
            {"mask_path": "mask.nii.gz", "classes": "spleen", "output_dir": "o"},
            "omit mask_path",
        ),
        ({"image_path": "scan.nii.gz", "output_dir": "o"}, "preset or model_id"),
        (
            {"mask_path": "", "output_dir": "o"},
            "mask_path",
        ),
        (
            {"image_path": "scan.nii.gz", "model_id": "measure", "output_dir": "o"},
            "segmentation model",
        ),
    ]
    for args, pattern in bad_cases:
        checked = medmlx.check_run("measure", root=tmp_path, **args)
        assert checked["run_ready"] is False
        assert pattern in (checked["reason"] or "")

    # Verify measure runs cleanly inside MCP with --restrict-root enabled
    # and rejects out-of-root paths nested inside model_arguments.
    async def run_mcp() -> None:
        async with Client(build_server(tmp_path, restrict_paths=True)) as client:
            blocked = await client.call_tool(
                "run_model",
                {
                    "model_id": "measure",
                    "arguments": {
                        "image_path": "scan.nii.gz",
                        "model_id": "fake-seg",
                        "model_arguments": {"extra_path": "../outside.nii.gz"},
                        "output_dir": "blocked-out",
                    },
                },
            )
            assert blocked.is_error
            started = await client.call_tool(
                "run_model",
                {
                    "model_id": "measure",
                    "arguments": {
                        "mask_path": "mask.nii.gz",
                        "image_path": "scan.nii.gz",
                        "preset": "prostate",
                        "psa": 4.0,
                        "output_dir": "mcp-out",
                    },
                },
            )
            job_id = tool_json(started, JobPayload)["job_id"]
            done = await client.call_tool("get_job", {"job_id": job_id, "wait_seconds": 15})
            job = tool_json(done, JobPayload)
            assert job["state"] == "completed", job["log_tail"]
            assert "outputs_error" not in job
            document = json.loads((tmp_path / "mcp-out" / "measurements.json").read_text())
            assert document["source"]["image_path"] == "scan.nii.gz"
            assert (tmp_path / document["source"]["mask_path"]).is_file()
            assert (tmp_path / "mcp-out" / "measurements.csv").is_file()
            assert (tmp_path / "mcp-out" / "report.txt").is_file()
            assert (tmp_path / "mcp-out" / "preview.png").is_file()

    anyio.run(run_mcp)


def test_organ_presets_run_only_the_totalsegmentator_organs_network(
    measure_site: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from medmlx import registry
    from medmlx.workflows.measure import MeasurePreset, SegmentationMode, validate_arguments

    with (measure_site / "fakemlx" / "__init__.py").open("a") as stream:
        stream.write("""
def run_totalseg(*, image_path, output_dir, classes=None, mode="standard", model_part=None,
                 roi_subset=None):
    raise AssertionError("Unexpected inference")
""")
    spec = registry.ModelSpec(
        id="totalsegmentator", label="TotalSegmentator", task="segmentation",
        run="fakemlx:run_totalseg", readiness=None, summary=None, package=None, version=None,
        entry_point="totalsegmentator = fakemlx:TS", requires_weights=False,
    )

    def get_model(_name: str) -> registry.ModelSpec:
        return spec

    monkeypatch.setattr(registry, "get_model", get_model)
    scan = tmp_path / "ct.nii.gz"

    def model_part(
        preset: MeasurePreset, *, mode: SegmentationMode | None = None,
        model_id: str | None = None, model_arguments: dict[str, JsonValue] | None = None,
    ) -> object:
        call = validate_arguments(
            output_dir=tmp_path / "out", image_path=scan, preset=preset, mode=mode,
            model_id=model_id, model_arguments=model_arguments,
        )
        assert call is not None
        return call.arguments.get("model_part")

    assert model_part("liver") == model_part("spleen") == model_part("kidneys") == "organs"
    assert model_part("liver", mode="fast") is None
    assert model_part("liver", model_id="totalsegmentator") is None
    assert model_part("liver", model_arguments={"roi_subset": ["liver"]}) is None


def test_kothari_c_weights_slices_by_area(tmp_path: Path) -> None:
    # Per-slice areas 16, 12, 6, 3, 1 voxels: ratios 1, 0.75, 0.375, 0.1875, 0.0625 give
    # C = (1 + 1 + 0.5 + 0 + 0) slices x 2 mm thickness.
    bleed = np.zeros((8, 8, 5), dtype=np.uint8)
    bleed[0:4, 0:4, 0] = 1
    bleed[0:4, 0:3, 1] = 1
    bleed[0:3, 0:2, 2] = 1
    bleed[0:3, 0, 3] = 1
    bleed[0, 0, 4] = 1
    bleed_path = _save_nifti(tmp_path / "bleed.nii.gz", bleed, np.diag([1.0, 1.0, 2.0, 1.0]))
    res = run(
        mask_path=bleed_path, preset="hemorrhage", labels={"1": "ich"}, preview=False,
        output_dir=tmp_path / "bleed",
    )
    summary = cast(dict[str, JsonValue], cast(dict[str, object], res["details"])["summary"])
    assert summary["abc2_c_mm"] == pytest.approx(5.0)

def test_prostate_ignores_non_prostate_peripheral_lesion(tmp_path: Path) -> None:
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    mask = np.zeros((20, 20, 20), dtype=np.uint8)
    mask[5:10, 6:11, 5:10] = 1  # 125 voxels = 1.0 mL
    mask[10:15, 6:11, 5:10] = 2  # 125 voxels = 1.0 mL
    path = _save_nifti(tmp_path / "prostate_lung.nii.gz", mask, affine)

    res = run(
        mask_path=path,
        preset="prostate",
        labels={"1": "prostate", "2": "peripheral lung nodule"},
        psa=4.0,
        preview=False,
        output_dir=tmp_path / "out-lung-nodule",
    )
    summary = cast(dict[str, JsonValue], cast(dict[str, object], res["details"])["summary"])
    assert summary["prostate_volume_ml"] == pytest.approx(1.0, abs=1e-3)
    assert summary["psa_density_ng_ml2"] == pytest.approx(4.0, abs=1e-4)
    assert "peripheral_zone_ml" not in summary

    zone_res = run(
        mask_path=path,
        preset="prostate",
        labels={"1": "prostate", "2": "peripheral zone tumor"},
        psa=4.0,
        preview=False,
        output_dir=tmp_path / "out-pz-tumor",
    )
    zone_summary = cast(
        dict[str, JsonValue], cast(dict[str, object], zone_res["details"])["summary"],
    )
    assert zone_summary["prostate_volume_ml"] == pytest.approx(2.0, abs=1e-3)
    assert zone_summary["psa_density_ng_ml2"] == pytest.approx(2.0, abs=1e-4)

    sided = run(
        mask_path=path, preset="prostate", labels={"1": "prostate", "2": "left prostate lesion"},
        psa=4.0, preview=False, output_dir=tmp_path / "out-sided-lesion",
    )
    side_summary = cast(dict[str, JsonValue], cast(dict[str, object], sided["details"])["summary"])
    assert side_summary["prostate_volume_ml"] == pytest.approx(2.0)
    assert side_summary["psa_density_ng_ml2"] == pytest.approx(2.0)


def test_solitary_unsided_kidney_laterality_unavailable_and_padding_invariant(
    tmp_path: Path,
) -> None:
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    mask = np.zeros((30, 6, 4), dtype=np.uint8)
    mask[14:19, 1:5, 1:3] = 1  # 40 voxels
    mask[19:26, 2:3, 1:2] = 1  # 7 connected voxels -> 47 voxels = 0.376 mL
    # Pad only on the +X side so image center shifts past the solitary kidney.
    padded = np.zeros((50, 6, 4), dtype=np.uint8)
    padded[:30] = mask

    for tag, volume in (("base", mask), ("padded", padded)):
        path = _save_nifti(tmp_path / f"solitary_{tag}.nii.gz", volume, affine)
        res = run(
            mask_path=path,
            preset="kidneys",
            labels={"1": "kidney"},
            height_cm=175.0,
            preview=False,
            output_dir=tmp_path / f"out-solitary-{tag}",
        )
        summary = cast(dict[str, JsonValue], cast(dict[str, object], res["details"])["summary"])
        assert summary["right_kidney_ml"] is None
        assert summary["left_kidney_ml"] is None
        assert summary["right_kidney_cc_length_mm"] is None
        assert summary["left_kidney_cc_length_mm"] is None
        assert summary["total_kidney_volume_ml"] == pytest.approx(0.376, abs=1e-3)
        assert summary["height_adjusted_tkv_ml_per_m"] == pytest.approx(0.376 / 1.75, abs=1e-2)
        assert summary["lateralization_method"] == "unavailable"
        report = Path(cast(dict[str, str], res["outputs"])["report"]).read_text(encoding="utf-8")
        assert "laterality unavailable" in report
        assert "None mL" not in report

    # Explicit unilateral kidney keeps exact side-specific measures; empty kidney mask is zero.
    explicit_res = run(
        mask_path=tmp_path / "solitary_base.nii.gz",
        preset="kidneys",
        labels={"1": "right kidney"},
        preview=False,
        output_dir=tmp_path / "out-solitary-explicit",
    )
    explicit_sum = cast(
        dict[str, JsonValue], cast(dict[str, object], explicit_res["details"])["summary"],
    )
    assert explicit_sum["right_kidney_ml"] == pytest.approx(0.376, abs=1e-3)
    assert explicit_sum["left_kidney_ml"] is None
    assert "lateralization_method" not in explicit_sum

    empty_kid = _save_nifti(
        tmp_path / "empty_kid.nii.gz", np.zeros((8, 6, 4), dtype=np.uint8), affine,
    )
    empty_res = run(
        mask_path=empty_kid,
        preset="kidneys",
        labels={"1": "kidney"},
        preview=False,
        output_dir=tmp_path / "out-empty-kid",
    )
    empty_sum = cast(dict[str, JsonValue], cast(dict[str, object], empty_res["details"])["summary"])
    assert empty_sum["total_kidney_volume_ml"] == 0.0
    assert empty_sum["right_kidney_ml"] is None
    assert empty_sum["left_kidney_ml"] is None


@pytest.mark.parametrize("tumor", ["tumor", "right renal tumor", "kidney tumor"])
def test_kidney_volume_includes_tumor_but_not_other_organs(tmp_path: Path, tumor: str) -> None:
    mask = np.zeros((10, 10, 24), dtype=np.uint8)
    mask[:, :, :10] = 1
    mask[:, :, 10:12] = 3
    mask[:, :, 12:20] = 2
    mask[:, :, 20:] = 4
    run(
        mask_path=_save_nifti(tmp_path / "kidney.nii", mask, np.eye(4)), preset="kidneys",
        labels={"1": "right kidney", "2": tumor, "3": "right kidney cyst", "4": "liver tumor"},
        height_cm=175, preview=False, output_dir=tmp_path / "out",
    )
    summary = json.loads((tmp_path / "out/measurements.json").read_text())["summary"]
    assert summary["total_kidney_volume_ml"] == 2
    assert summary["total_tumor_volume_ml"] == 0.8
    assert summary["height_adjusted_tkv_ml_per_m"] == 1.14
    if tumor == "right renal tumor":
        assert summary["right_kidney_ml"] == 2
        assert summary["right_kidney_tumor_ml"] == 0.8
        assert summary["right_kidney_cc_length_mm"] == 20
    else:
        assert summary["right_kidney_ml"] is None


def test_unsided_kidney_cysts_alone_do_not_lateralize(tmp_path: Path) -> None:
    affine = np.diag([2.0, 2.0, 2.0, 1.0])

    # Two separated cysts without parenchyma must not establish a kidney midline.
    cysts_only = np.zeros((20, 6, 4), dtype=np.uint8)
    cysts_only[2:5, 1:4, 1:3] = 1  # 18 voxels = 0.144 mL
    cysts_only[12:15, 1:4, 1:3] = 1  # 18 voxels = 0.144 mL
    co_res = run(
        mask_path=_save_nifti(tmp_path / "cysts_only.nii.gz", cysts_only, affine),
        preset="kidneys",
        labels={"1": "kidney cyst"},
        preview=False,
        output_dir=tmp_path / "out-cysts-only",
    )
    co_sum = cast(dict[str, JsonValue], cast(dict[str, object], co_res["details"])["summary"])
    assert co_sum["right_kidney_ml"] is None and co_sum["left_kidney_ml"] is None
    assert co_sum["right_kidney_parenchyma_ml"] is None
    assert co_sum["left_kidney_parenchyma_ml"] is None
    assert co_sum["right_kidney_cyst_ml"] is None and co_sum["left_kidney_cyst_ml"] is None
    assert co_sum["total_cyst_volume_ml"] == pytest.approx(0.288, abs=1e-3)
    assert co_sum["total_kidney_volume_ml"] is None
    assert co_sum["lateralization_method"] == "unavailable"
    co_report = Path(cast(dict[str, str], co_res["outputs"])["report"]).read_text(encoding="utf-8")
    assert "laterality unavailable" in co_report
    assert "None mL" not in co_report

    # One parenchyma component plus a detached cyst also lacks bilateral parenchyma evidence.
    one_par_cyst = np.zeros((20, 6, 4), dtype=np.uint8)
    one_par_cyst[2:6, 1:5, 1:3] = 1  # 32 voxels = 0.256 mL
    one_par_cyst[12:15, 1:5, 1:3] = 2  # 24 voxels = 0.192 mL
    opc_res = run(
        mask_path=_save_nifti(tmp_path / "one_par_cyst.nii.gz", one_par_cyst, affine),
        preset="kidneys",
        labels={"1": "kidney", "2": "kidney cyst"},
        preview=False,
        output_dir=tmp_path / "out-one-par-cyst",
    )
    opc_sum = cast(dict[str, JsonValue], cast(dict[str, object], opc_res["details"])["summary"])
    assert opc_sum["right_kidney_ml"] is None and opc_sum["left_kidney_ml"] is None
    assert opc_sum["right_kidney_parenchyma_ml"] is None
    assert opc_sum["left_kidney_parenchyma_ml"] is None
    assert opc_sum["right_kidney_cyst_ml"] is None and opc_sum["left_kidney_cyst_ml"] is None
    assert opc_sum["total_cyst_volume_ml"] == pytest.approx(0.192, abs=1e-3)
    assert opc_sum["total_kidney_volume_ml"] == pytest.approx(0.448, abs=1e-3)
    assert opc_sum["lateralization_method"] == "unavailable"


def test_unsided_fragments_with_a_cyst_only_report_combined_volume(tmp_path: Path) -> None:
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    mask = np.zeros((30, 6, 4), dtype=np.uint8)  # image_center_x = 29.0 mm
    mask[2:6, 1:5, 1:3] = 1  # left kidney, X=4..10 mm: 32 voxels = 0.256 mL
    mask[10:14, 1:5, 1:3] = 1  # right kidney, X=20..26 mm: 32 voxels = 0.256 mL
    mask[14:29, 1:5, 1:3] = 2  # lateral right cyst, X=28..56 mm: 120 voxels = 0.960 mL
    path = _save_nifti(tmp_path / "kidneys_cyst.nii.gz", mask, affine)

    res = run(
        mask_path=path,
        preset="kidneys",
        labels={"1": "kidney", "2": "kidney cyst"},
        preview=False,
        output_dir=tmp_path / "out-kidneys-cyst",
    )
    summary = cast(dict[str, JsonValue], cast(dict[str, object], res["details"])["summary"])
    assert summary["total_kidney_volume_ml"] == pytest.approx(1.472)
    assert summary["total_cyst_volume_ml"] == pytest.approx(0.96)
    assert summary["right_kidney_ml"] is summary["left_kidney_ml"] is None
    assert summary["lateralization_method"] == "unavailable"


def test_liver_plural_cancers_counts_as_lesion(tmp_path: Path) -> None:
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    mask = np.zeros((20, 20, 20), dtype=np.uint8)
    mask[5:10, 6:11, 5:10] = 1  # 125 voxels = 1.0 mL
    mask[10:15, 6:11, 5:10] = 2  # 125 voxels = 1.0 mL
    path = _save_nifti(tmp_path / "liver_cancers.nii.gz", mask, affine)

    res = run(
        mask_path=path,
        preset="liver",
        labels={"1": "liver", "2": "liver cancers"},
        preview=False,
        output_dir=tmp_path / "out-liver-cancers",
    )
    summary = cast(dict[str, JsonValue], cast(dict[str, object], res["details"])["summary"])
    assert summary["liver_volume_ml"] == pytest.approx(2.0, abs=1e-3)
    assert summary["liver_parenchyma_ml"] == pytest.approx(1.0, abs=1e-3)
    assert summary["lesion_volume_ml"] == pytest.approx(1.0, abs=1e-3)
    assert summary["tumor_burden_percent"] == pytest.approx(50.0, abs=1e-2)


def test_liver_rejects_bound_pancreas_vocab_and_empty_lesion_only_stays_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from medmlx import registry

    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    cancer_only = np.zeros((8, 8, 4), dtype=np.uint8)
    cancer_only[2:4, 2:4, 1:3] = 2  # 8 voxels = 0.064 mL
    cancer_only_path = _save_nifti(tmp_path / "cancer_only.nii.gz", cancer_only, affine)
    empty_path = _save_nifti(
        tmp_path / "empty_lv.nii.gz", np.zeros((8, 8, 4), dtype=np.uint8), affine,
    )

    pancreas_spec = registry.ModelSpec(
        id="nnunet-pancreas",
        label="Pancreas Fake",
        task="segmentation",
        run="fakemlx:fake_seg.run",
        readiness=None,
        summary=None,
        package="pancreas-fake-mlx",
        version="0.0",
        entry_point="nnunet-pancreas = fakemlx:PANCREAS_FAKE",
        requires_weights=False,
        labels=((1, "pancreas"), (2, "cancer")),
    )
    orig_get_model = registry.get_model

    def fake_get_model(name: str) -> registry.ModelSpec:
        return pancreas_spec if name == "nnunet-pancreas" else orig_get_model(name)

    with monkeypatch.context() as patch:
        patch.setattr(registry, "get_model", fake_get_model)
        with pytest.raises(InvalidInputError, match="preset='liver'"):
            run(
                mask_path=cancer_only_path,
                preset="liver",
                model_id="nnunet-pancreas",
                preview=False,
                output_dir=tmp_path / "out-pancreas-model-cancer",
            )

    for tag, path in (("cancer-only", cancer_only_path), ("empty", empty_path)):
        with pytest.raises(InvalidInputError, match="preset='liver'"):
            run(
                mask_path=path,
                preset="liver",
                labels={"1": "pancreas", "2": "cancer"},
                preview=False,
                output_dir=tmp_path / f"out-pancreas-{tag}",
            )

    # Bound liver+cancer vocabulary with cancer alone still measures lesion-only cleanly.
    liver_cancer_only = run(
        mask_path=cancer_only_path,
        preset="liver",
        labels={"1": "liver", "2": "cancer"},
        preview=False,
        output_dir=tmp_path / "out-liver-cancer-only",
    )
    lco = cast(
        dict[str, JsonValue], cast(dict[str, object], liver_cancer_only["details"])["summary"],
    )
    assert lco["lesion_volume_ml"] == pytest.approx(0.064, abs=1e-3)
    assert lco["liver_volume_ml"] is None and lco["tumor_burden_percent"] is None

    # Empty liver lesion-only declarations report 0 mL lesion but unavailable liver and burden.
    for tag, label_name in (("lesions", "liver_lesions"), ("hcc", "HCC")):
        res = run(
            mask_path=empty_path,
            preset="liver",
            labels={"1": label_name},
            preview=False,
            output_dir=tmp_path / f"out-empty-{tag}",
        )
        summary = cast(dict[str, JsonValue], cast(dict[str, object], res["details"])["summary"])
        assert summary["lesion_volume_ml"] == 0.0
        assert summary["liver_volume_ml"] is None
        assert summary["liver_parenchyma_ml"] is None
        assert summary["tumor_burden_percent"] is None
        report = Path(cast(dict[str, str], res["outputs"])["report"]).read_text(encoding="utf-8")
        assert "Liver: n/a" in report
        assert "lesions 0.0 mL (n/a)" in report

    # Legitimate empty whole-organ liver declarations keep exact zero liver volume.
    empty_whole = run(
        mask_path=empty_path,
        preset="liver",
        labels={"1": "liver"},
        preview=False,
        output_dir=tmp_path / "out-empty-whole-liver",
    )
    ew_sum = cast(dict[str, JsonValue], cast(dict[str, object], empty_whole["details"])["summary"])
    assert ew_sum["liver_volume_ml"] == 0.0
    assert "lesion_volume_ml" not in ew_sum

    empty_pair = run(
        mask_path=empty_path,
        preset="liver",
        labels={"1": "liver", "2": "cancer"},
        preview=False,
        output_dir=tmp_path / "out-empty-liver-pair",
    )
    ep_sum = cast(dict[str, JsonValue], cast(dict[str, object], empty_pair["details"])["summary"])
    assert ep_sum["liver_volume_ml"] == 0.0
    assert ep_sum["lesion_volume_ml"] == 0.0
    assert ep_sum["tumor_burden_percent"] is None


def test_presets_reject_ambiguous_and_partial_organ_labels(tmp_path: Path) -> None:
    mask = np.zeros((12, 8, 6), dtype=np.uint8)
    mask[1:6, 1:6, 1:3] = 16  # 50 voxels at 8 mm³ = 0.4 mL
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    path = _save_nifti(tmp_path / "partial.nii.gz", mask, affine)
    legacy = "prostate or uterus (deprecated)"
    for name in (legacy, "prostate/uterus", "prostate cyst", "prostate urethra", "prostate bed"):
        with pytest.raises(InvalidInputError, match="preset='prostate'"):
            run(mask_path=path, preset="prostate", labels={"16": name}, psa=2.0,
                preview=False, output_dir=tmp_path / "invalid")
    for name in ("renal collecting system", "renal cortex", "right kidney cortex"):
        with pytest.raises(InvalidInputError, match="preset='kidneys'"):
            run(mask_path=path, preset="kidneys", labels={"16": name},
                preview=False, output_dir=tmp_path / "invalid")

    labels = {"16": legacy, "1": "prostate central gland"}
    with pytest.raises(InvalidInputError, match="Ambiguous"):
        run(mask_path=path, preset="prostate", labels=labels, psa=2.0,
            preview=False, output_dir=tmp_path / "ambiguous")

    mask[6:11, 1:6, 1:3] = 1
    mixed = _save_nifti(tmp_path / "mixed.nii.gz", mask, affine)
    result = run(mask_path=mixed, preset="prostate", labels=labels, psa=2.0,
                 preview=False, output_dir=tmp_path / "gland")
    summary = cast(dict[str, JsonValue], cast(dict[str, object], result["details"])["summary"])
    assert summary["prostate_volume_ml"] == pytest.approx(0.4)
    assert summary["psa_density_ng_ml2"] == pytest.approx(5.0)

    result = run(mask_path=mixed, preset="kidneys",
                 labels={"16": "renal cortex", "1": "left renal parenchyma"},
                 preview=False, output_dir=tmp_path / "kidneys")
    summary = cast(dict[str, JsonValue], cast(dict[str, object], result["details"])["summary"])
    assert summary["left_kidney_ml"] == summary["total_kidney_volume_ml"] == pytest.approx(0.4)


def test_resume_restores_only_missing_measurements(measure_site: Path, tmp_path: Path) -> None:
    _save_nifti(tmp_path / "scan.nii", np.ones((16, 16, 8), dtype=np.float32), np.eye(4))

    def batch(*, resume: bool) -> int:
        with medmlx.start_cohort(
            "measure", root=tmp_path, checkpoint_dir="receipts", resume=resume,
            preparation={"model_id": "fake-seg"},
            cases=[{"case_id": key, "image_path": "scan.nii", "output_dir": key, "preview": False}
                   for key in ("a", "b")],
        ) as job:
            return sum(case.ok for case in job.wait().cases)

    assert batch(resume=False) == 2
    mask = tmp_path / "a/mask.nii.gz"
    before = mask.stat().st_mtime_ns
    report = tmp_path / "a/report.txt"
    report.unlink()
    unrelated = tmp_path / "a/notes"
    unrelated.write_text("retain")
    assert batch(resume=True) == 1
    assert not report.exists() and unrelated.read_text() == "retain"
    unrelated.unlink()
    assert batch(resume=True) == 2
    assert report.is_file() and mask.stat().st_mtime_ns == before
    document = tmp_path / "a/measurements.json"
    document.unlink()
    assert batch(resume=True) == 2
    assert (tmp_path / json.loads(document.read_text())["source"]["mask_path"]) == mask
    assert batch(resume=True) == 2

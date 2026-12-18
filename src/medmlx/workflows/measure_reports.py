"""Build and publish one measurement report, table and optional overlay together."""

from __future__ import annotations

import csv
import json
import shutil
from collections.abc import Mapping, Sequence
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING

from medmlx_core.errors import InvalidInputError
from medmlx_core.outputs import Artifact, artifact, validate_outputs

from medmlx import dicom_run, provenance
from medmlx.cohort_files import csv_cell
from medmlx.outputs import measurement_preview
from medmlx.payloads import JsonValue
from medmlx.workflows.measure_presets import PRESETS, MeasurePreset, build_clinical_summary

if TYPE_CHECKING:
    import nibabel

    from medmlx.workflows.measure_geometry import LoadedVolumes, StructureMeasurement

_CSV_BASE_COLUMNS: tuple[str, ...] = (
    "case_id",
    "label",
    "structure",
    "voxels",
    "volume_ml",
    "equivalent_diameter_mm",
    "extent_rl_mm",
    "extent_ap_mm",
    "extent_si_mm",
    "axial_longest_diameter_mm",
    "axial_short_diameter_mm",
    "axial_longest_slice",
    "max_axial_area_cm2",
    "max_3d_diameter_mm",
    "components",
    "largest_component_ml",
    "centroid_r_mm",
    "centroid_a_mm",
    "centroid_s_mm",
)
_CSV_INTENSITY_COLUMNS: tuple[str, ...] = (
    "intensity_mean",
    "intensity_median",
    "intensity_std",
    "intensity_iqr",
    "intensity_p5",
    "intensity_p95",
    "intensity_min",
    "intensity_max",
)


def _write_csv(
    path: Path, case_id: str, structures: Sequence[StructureMeasurement], *, has_intensity: bool,
) -> None:
    columns = (
        (*_CSV_BASE_COLUMNS, *_CSV_INTENSITY_COLUMNS) if has_intensity else _CSV_BASE_COLUMNS
    )
    rows: list[dict[str, str]] = []
    for item in structures:
        raw: dict[str, JsonValue] = {
            "case_id": case_id,
            "label": item["label"],
            "structure": item["name"] or f"label_{item['label']}",
            "voxels": item["voxels"],
            "volume_ml": item["volume_ml"],
            "equivalent_diameter_mm": item["equivalent_diameter_mm"],
            "extent_rl_mm": item["extent_rl_mm"],
            "extent_ap_mm": item["extent_ap_mm"],
            "extent_si_mm": item["extent_si_mm"],
            "axial_longest_diameter_mm": item["axial_longest_diameter_mm"],
            "axial_short_diameter_mm": item["axial_short_diameter_mm"],
            "axial_longest_slice": item["axial_longest_slice"],
            "max_axial_area_cm2": item["max_axial_area_cm2"],
            "max_3d_diameter_mm": item["max_3d_diameter_mm"],
            "components": item["components"],
            "largest_component_ml": item["largest_component_ml"],
            "centroid_r_mm": item["centroid_ras_mm"][0],
            "centroid_a_mm": item["centroid_ras_mm"][1],
            "centroid_s_mm": item["centroid_ras_mm"][2],
        }
        if has_intensity:
            stats = item["intensity"]
            for key in ("mean", "median", "std", "iqr", "p5", "p95", "min", "max"):
                raw[f"intensity_{key}"] = None if stats is None else stats[key]
        rows.append({col: csv_cell(raw.get(col)) for col in columns})

    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _ml(value: object) -> str:
    return "n/a" if value is None else f"{value} mL"


def _format_report(
    case_id: str,
    preset: MeasurePreset | None,
    model_id: str | None,
    structures: Sequence[StructureMeasurement],
    summary: Mapping[str, JsonValue],
) -> str:
    header = f"Case: {case_id}"
    if preset is not None:
        header += f" | Preset: {preset}"
    if model_id is not None:
        header += f" | Model: {model_id}"
    lines = [header, ""]

    if preset == "prostate":
        vol = summary.get("prostate_volume_ml")
        line = f"Prostate volume: {vol} mL"
        if "extent_rl_mm" in summary:
            line += (
                f" ({summary.get('extent_rl_mm')} x {summary.get('extent_ap_mm')} x "
                f"{summary.get('extent_si_mm')} mm RL x AP x SI)"
            )
        lines.append(line)
        if "peripheral_zone_ml" in summary:
            lines.append(
                f"Zones: peripheral {summary['peripheral_zone_ml']} mL, "
                f"transition {summary['transition_zone_ml']} mL"
            )
        if "psa_ng_ml" in summary:
            psad = summary.get("psa_density_ng_ml2")
            psad_text = "n/a" if psad is None else f"{psad} ng/mL^2"
            lines.append(f"PSA: {summary['psa_ng_ml']} ng/mL | PSA density: {psad_text}")
        lines.append("")
    elif preset == "kidneys":
        def _kidney_line(title: str, total: str, suffix: str) -> str:
            right, left = (summary.get(f"{side}_kidney{suffix}_ml") for side in ("right", "left"))
            sides = "laterality unavailable"
            if right is not None or left is not None:
                sides = f"right {_ml(right)}, left {_ml(left)}"
            return f"{title}: {_ml(summary[total])} ({sides})"

        lines.append(_kidney_line("Total kidney volume", "total_kidney_volume_ml", ""))
        if "total_cyst_volume_ml" in summary:
            lines.append(_kidney_line("Kidney cysts", "total_cyst_volume_ml", "_cyst"))
        if "height_adjusted_tkv_ml_per_m" in summary:
            lines.append(
                f"Height-adjusted TKV: {summary['height_adjusted_tkv_ml_per_m']} mL/m "
                f"(height {summary['height_cm']} cm)"
            )
        lines.append("")
    elif preset == "hemorrhage":
        lines.append(
            f"Hemorrhage volume: {summary['hemorrhage_volume_ml']} mL "
            f"({summary['foci_count']} focus/foci; largest {summary['largest_focus_ml']} mL)"
        )
        if "abc2_a_mm" in summary:
            foci = summary.get("foci_count")
            basis = (
                f"sum of {foci} foci; largest focus: "
                if isinstance(foci, int) and foci > 1
                else ""
            )
            lines.append(
                f"ABC/2 reference: {summary['abc2_volume_ml']} mL "
                f"({basis}A={summary['abc2_a_mm']} mm, B={summary['abc2_b_mm']} mm, "
                f"C={summary['abc2_c_mm']} mm; diff {summary['abc2_vs_mask_diff_ml']:+} mL)"
            )
        lines.append("")
    elif preset == "effusion":
        if summary["pleural_effusion_total_ml"] is None:
            lines.append("Pleural effusion: n/a")
        else:
            lines.append(
                f"Pleural effusion: {summary['pleural_effusion_total_ml']} mL total "
                f"(right {summary['right_pleural_effusion_ml']} mL, "
                f"left {summary['left_pleural_effusion_ml']} mL; "
                f"midline from {summary['midline_source']})"
            )
        lines.append(f"Pericardial effusion: {_ml(summary['pericardial_effusion_ml'])}")
        lines.append("")
    elif preset == "spleen":
        if "craniocaudal_length_mm" in summary:
            lines.append(
                f"Spleen: {summary['spleen_volume_ml']} mL | "
                f"CC length {summary['craniocaudal_length_mm']} mm | "
                f"max 3D {summary['max_3d_diameter_mm']} mm | "
                f"splenic index {summary['splenic_index_cm3']} cm^3"
            )
        else:
            lines.append(f"Spleen: {summary['spleen_volume_ml']} mL")
        lines.append("")
    elif preset == "liver":
        liver_vol = summary.get("liver_volume_ml")
        line = (
            "Liver: n/a (parenchyma not segmented)"
            if liver_vol is None
            else f"Liver: {liver_vol} mL"
        )
        if summary.get("craniocaudal_length_mm") is not None:
            line += f" | CC length {summary['craniocaudal_length_mm']} mm"
        if "lesion_volume_ml" in summary:
            burden = summary.get("tumor_burden_percent")
            burden_text = "n/a" if burden is None else f"{burden}%"
            line += f" | lesions {summary['lesion_volume_ml']} mL ({burden_text})"
        lines.append(line)
        lines.append("")

    if not structures:
        lines.append("No foreground structures detected.")
    else:
        for item in structures:
            label_name = item["name"] or f"label_{item['label']}"
            detail = (
                f"- {label_name} (label {item['label']}): {item['volume_ml']} mL | "
                f"RLxAPxSI {item['extent_rl_mm']} x {item['extent_ap_mm']} x "
                f"{item['extent_si_mm']} mm | "
                f"axial {item['axial_longest_diameter_mm']} x {item['axial_short_diameter_mm']} mm "
                f"(z={item['axial_longest_slice']}) | "
                f"3D max {item['max_3d_diameter_mm']} mm | "
                f"eq. diam {item['equivalent_diameter_mm']} mm"
            )
            if item["intensity"] is not None:
                stats = item["intensity"]
                detail += f" | intensity mean {stats['mean']:.1f} (median {stats['median']:.1f})"
            lines.append(detail)
    return "\n".join(lines) + "\n"


def _select_preview_window(
    preset: MeasurePreset | None, loaded: LoadedVolumes,
) -> str | None:
    if preset is None or loaded.scan_data is None:
        return None
    window = PRESETS[preset].ct_window
    if window is None:
        return None
    import numpy as np

    # Only apply CT HU presets when the scan intensity range actually includes air HU.
    scan = loaded.scan_data
    finite = scan[np.isfinite(scan)]
    if finite.size and float(finite.min()) < -500.0:
        return window
    return None


def _source_path(path: Path) -> str:
    """Keep paths under a run root valid after its private mirror is removed."""
    resolved = path.expanduser().resolve()
    root = Path.cwd()
    return (resolved.relative_to(root) if resolved.is_relative_to(root) else resolved).as_posix()


def publish_measurements(
    *,
    stage: Path,
    destination: Path,
    case_id: str,
    preset: MeasurePreset | None,
    model_id: str | None,
    mask_path: Path,
    image_path: Path | None,
    label_names: Mapping[int, str],
    segmented_mask: tuple[Path, Artifact] | None,
    source_image: Path | None = None,
    registered_role: str | None = None,
    intensity_channel: str | None = None,
    seg_channel: str | None = None,
    seg_image: Path | None = None,
    providers: dict[str, JsonValue] | None = None,
    volumes: Mapping[Path, nibabel.Nifti1Image] | None = None,
    psa: float | None,
    height_cm: float | None,
    per_component: bool,
    preview: bool,
) -> dict[str, object]:
    from medmlx.workflows.measure_geometry import load_canonical_volumes, measure_structures

    loaded = load_canonical_volumes(mask_path, image_path=image_path, volumes=volumes)
    if model_id and model_id.startswith("nnunet-") and label_names:
        unknown = [value for value, _ in loaded.counts if value and value not in label_names]
        if unknown:
            raise InvalidInputError(
                f"{model_id} has no labels for foreground values {unknown}. "
                "Check the mask and model ID or supply explicit labels."
            )
    structures = measure_structures(
        loaded, label_names=label_names, per_component=per_component,
    )
    summary = build_clinical_summary(
        preset, loaded, structures, label_names, psa=psa, height_cm=height_cm,
    )

    stage_paths: dict[str, Path] = {}
    artifacts: dict[str, Artifact] = {}

    if segmented_mask is not None:
        src_mask, mask_artifact = segmented_mask
        suffix = ".nii.gz" if src_mask.name.lower().endswith(".nii.gz") else src_mask.suffix
        staged_mask = stage / f"mask{suffix}"
        if src_mask.resolve().is_relative_to(stage.resolve()):
            src_mask.rename(staged_mask)
        else:
            shutil.copy2(src_mask, staged_mask)
        seg_dir = stage / "_seg"
        if seg_dir.exists():
            shutil.rmtree(seg_dir)
        stage_paths["mask"] = staged_mask
        artifacts["mask"] = mask_artifact
        effective_mask = staged_mask
        published_mask_path = _source_path(destination / staged_mask.name)
    else:
        effective_mask = mask_path
        published_mask_path = _source_path(mask_path)

    json_path = stage / "measurements.json"
    csv_path = stage / "measurements.csv"
    report_path = stage / "report.txt"

    original = source_image or image_path
    recorded_image = dicom_run.active_dicom_source(original) or original
    history = provenance.workflow(
        providers or {},
        provenance.parameters({
            "preset": preset, "labels": label_names, "per_component": per_component,
            "preview": preview, "psa": psa, "height_cm": height_cm,
        }),
        {"orientation": "closest canonical RAS", "affine_mm": loaded.affine_mm.tolist(),
         "resampled": registered_role is not None, "registered_image": registered_role,
         "intensity_channel": intensity_channel, "seg_channel": seg_channel},
    )
    document: dict[str, object] = {
        "schema_version": 1,
        "provenance": history,
        "case_id": case_id,
        "source": {
            "mode": "segment_and_measure" if segmented_mask is not None else "mask_only",
            "preset": preset,
            "model_id": model_id,
            "mask_path": published_mask_path,
            "image_path": None if recorded_image is None else _source_path(recorded_image),
            "series_uid": dicom_run.active_series_uid(original),
            "seg_series_uid": dicom_run.active_series_uid(seg_image or original),
            "intensity_channel": intensity_channel, "seg_channel": seg_channel,
            "registered_image": registered_role,
        },
        "geometry": loaded.geometry,
        "structures": structures,
        "summary": summary,
    }
    json_path.write_text(json.dumps(document, indent=2, allow_nan=False), encoding="utf-8")
    _write_csv(csv_path, case_id, structures, has_intensity=loaded.scan_data is not None)
    report_path.write_text(
        _format_report(case_id, preset, model_id, structures, summary), encoding="utf-8",
    )

    stage_paths["measurements"] = json_path
    stage_paths["measurements_table"] = csv_path
    stage_paths["report"] = report_path
    artifacts["measurements"] = artifact(kind="report", coordinate_space="not_applicable")
    artifacts["measurements_table"] = artifact(
        kind="measurement", coordinate_space="not_applicable",
    )
    artifacts["report"] = artifact(kind="report", coordinate_space="not_applicable")

    if preview and find_spec("PIL") is not None:
        png = measurement_preview(
            effective_mask, loaded.mask_image, loaded.mask_data, loaded.scan_data,
            label_names or None,
            "outputs" if segmented_mask is not None else (
                "declaration" if model_id is not None and label_names else None
            ),
            _select_preview_window(preset, loaded),
        )
        preview_path = stage / "preview.png"
        preview_path.write_bytes(png)
        stage_paths["preview"] = preview_path
        artifacts["preview"] = artifact(kind="preview", coordinate_space="not_applicable")

    outputs = {
        role: (destination / path.relative_to(stage)).as_posix()
        for role, path in stage_paths.items()
    }
    checked = validate_outputs({"outputs": outputs, "artifacts": artifacts})
    stage.rename(destination)

    details: dict[str, object] = {
        "provenance": history,
        "case_id": case_id,
        "mode": "segment_and_measure" if segmented_mask is not None else "mask_only",
        "preset": preset,
        "model_id": model_id,
        "structure_count": len(structures),
        "summary": summary,
    }
    return {"outputs": checked.paths, "artifacts": checked.artifacts, "details": details}

"""Organ presets, label interpretation and derived measurements on an admitted grid."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from medmlx_core.errors import InvalidInputError

from medmlx.payloads import JsonValue

if TYPE_CHECKING:
    from medmlx.workflows.measure_geometry import LoadedVolumes, StructureMeasurement

type MeasurePreset = Literal["prostate", "kidneys", "hemorrhage", "effusion", "spleen", "liver"]


@dataclass(frozen=True)
class _PresetSpec:
    default_model: str
    default_classes: tuple[str, ...] = ()
    single_structure_fallback: bool = False
    ct_window: str | None = None


PRESETS: dict[str, _PresetSpec] = {
    "prostate": _PresetSpec(
        default_model="nnunet-promise12",
        single_structure_fallback=True,
    ),
    "kidneys": _PresetSpec(
        default_model="totalsegmentator",
        default_classes=("kidney_right", "kidney_left", "kidney_cyst_right", "kidney_cyst_left"),
        ct_window="soft_tissue",
    ),
    "hemorrhage": _PresetSpec(
        default_model="totalsegmentator-cerebral-bleed",
        single_structure_fallback=True,
        ct_window="brain",
    ),
    "effusion": _PresetSpec(
        default_model="totalsegmentator-pleural-effusion",
        ct_window="soft_tissue",
    ),
    "spleen": _PresetSpec(
        default_model="totalsegmentator",
        default_classes=("spleen",),
        single_structure_fallback=True,
        ct_window="soft_tissue",
    ),
    "liver": _PresetSpec(
        default_model="totalsegmentator",
        default_classes=("liver",),
        single_structure_fallback=True,
        ct_window="liver",
    ),
}

def _norm(name: str | None) -> str:
    if name is None:
        return ""
    return " ".join(name.casefold().replace("_", " ").replace("-", " ").split())


def _matching_ids(
    structures: Sequence[StructureMeasurement],
    all_labels: Mapping[int, str],
    predicate: Callable[[str], bool],
) -> set[int]:
    ids = {value for value, name in all_labels.items() if value > 0 and predicate(_norm(name))}
    for row in structures:
        if row["name"] is not None and predicate(_norm(row["name"])):
            ids.add(row["label"])
    return ids


def _single_fallback_ids(
    structures: Sequence[StructureMeasurement], matched: set[int], preset: MeasurePreset,
) -> set[int]:
    if matched or not PRESETS[preset].single_structure_fallback:
        return matched
    if len(structures) == 1 and structures[0]["name"] is None:
        return {structures[0]["label"]}
    return matched


def build_clinical_summary(
    preset: MeasurePreset | None,
    loaded: LoadedVolumes,
    structures: Sequence[StructureMeasurement],
    all_labels: Mapping[int, str],
    *,
    psa: float | None,
    height_cm: float | None,
) -> dict[str, JsonValue]:
    from medmlx.workflows.measure_geometry import measure_label_union, split_right_left_ml

    voxel_ml = loaded.voxel_mm3 / 1000.0
    if preset is None:
        total_voxels = sum(row["voxels"] for row in structures)
        return {
            "structure_count": len(structures),
            "total_foreground_volume_ml": round(total_voxels * voxel_ml, 3),
        }

    by_label = {row["label"]: row for row in structures}

    def _exact_ml(label_ids: set[int]) -> float:
        return sum(by_label[v]["voxels"] for v in label_ids if v in by_label) * voxel_ml

    if preset == "prostate":
        zone_names = frozenset({
            "pz", "tz", "cg", "peripheral zone", "transition zone", "central gland",
        })
        ids = _single_fallback_ids(
            structures,
            _matching_ids(
                structures, all_labels, lambda text: "prostate" in text or text in zone_names,
            ),
            preset,
        )
        present = {label for label in ids if label in by_label}
        if not present:
            summary: dict[str, JsonValue] = {"prostate_volume_ml": 0.0}
            if psa is not None:
                summary["psa_ng_ml"] = psa
                summary["psa_density_ng_ml2"] = None
            return summary
        if len(present) == 1:
            gland = by_label[next(iter(present))]
            exact_vol = gland["voxels"] * voxel_ml
            vol = gland["volume_ml"]
            rl, ap, si = gland["extent_rl_mm"], gland["extent_ap_mm"], gland["extent_si_mm"]
            max_3d = gland["max_3d_diameter_mm"]
        else:
            union = measure_label_union(loaded, present)
            assert union is not None
            whole = union[0]
            exact_vol = whole["voxels"] * voxel_ml
            vol = whole["volume_ml"]
            rl, ap, si = whole["extent_rl_mm"], whole["extent_ap_mm"], whole["extent_si_mm"]
            max_3d = whole["max_3d_diameter_mm"]
        summary = {
            "prostate_volume_ml": vol,
            "extent_rl_mm": rl,
            "extent_ap_mm": ap,
            "extent_si_mm": si,
            "max_3d_diameter_mm": max_3d,
        }
        pz_ids = _matching_ids(
            structures, all_labels, lambda t: t == "pz" or "peripheral" in t,
        )
        tz_ids = _matching_ids(
            structures, all_labels, lambda t: t == "tz" or "transition" in t,
        )
        if pz_ids or tz_ids:
            summary["peripheral_zone_ml"] = round(_exact_ml(pz_ids), 3)
            summary["transition_zone_ml"] = round(_exact_ml(tz_ids), 3)
        if psa is not None:
            summary["psa_ng_ml"] = psa
            summary["psa_density_ng_ml2"] = round(psa / exact_vol, 4) if exact_vol > 0 else None
        return summary

    if preset == "kidneys":
        if any(row["name"] is None for row in structures):
            raise InvalidInputError(
                "Unnamed label(s) with preset='kidneys' require model_id or labels to identify "
                "all structures"
            )
        r_par = _matching_ids(
            structures, all_labels, lambda t: "kidney" in t and "right" in t and "cyst" not in t,
        )
        l_par = _matching_ids(
            structures, all_labels, lambda t: "kidney" in t and "left" in t and "cyst" not in t,
        )
        r_cyst = _matching_ids(
            structures, all_labels, lambda t: "kidney" in t and "right" in t and "cyst" in t,
        )
        l_cyst = _matching_ids(
            structures, all_labels, lambda t: "kidney" in t and "left" in t and "cyst" in t,
        )

        def _side(
            par_ids: set[int], cyst_ids: set[int],
        ) -> tuple[float, float, float, float | None, float | None]:
            par_exact = _exact_ml(par_ids)
            cyst_exact = _exact_ml(cyst_ids)
            present = {v for v in (par_ids | cyst_ids) if v in by_label}
            if not present:
                return 0.0, par_exact, cyst_exact, None, None
            if len(present) == 1:
                row = by_label[next(iter(present))]
                return (
                    row["voxels"] * voxel_ml, par_exact, cyst_exact,
                    row["extent_si_mm"], row["max_3d_diameter_mm"],
                )
            union = measure_label_union(loaded, present)
            assert union is not None
            whole = union[0]
            return (
                whole["voxels"] * voxel_ml, par_exact, cyst_exact,
                whole["extent_si_mm"], whole["max_3d_diameter_mm"],
            )

        r_exact, r_par_exact, r_cyst_exact, r_cc, r_max3d = _side(r_par, r_cyst)
        l_exact, l_par_exact, l_cyst_exact, l_cc, l_max3d = _side(l_par, l_cyst)
        tkv_exact = r_exact + l_exact
        summary = {
            "right_kidney_ml": round(r_exact, 3),
            "left_kidney_ml": round(l_exact, 3),
            "total_kidney_volume_ml": round(tkv_exact, 3),
            "right_kidney_cc_length_mm": r_cc,
            "right_kidney_max_diameter_mm": r_max3d,
            "left_kidney_cc_length_mm": l_cc,
            "left_kidney_max_diameter_mm": l_max3d,
        }
        if r_cyst or l_cyst:
            summary["right_kidney_parenchyma_ml"] = round(r_par_exact, 3)
            summary["left_kidney_parenchyma_ml"] = round(l_par_exact, 3)
            summary["right_kidney_cyst_ml"] = round(r_cyst_exact, 3)
            summary["left_kidney_cyst_ml"] = round(l_cyst_exact, 3)
            summary["total_cyst_volume_ml"] = round(r_cyst_exact + l_cyst_exact, 3)
        if height_cm is not None:
            summary["height_cm"] = height_cm
            summary["height_adjusted_tkv_ml_per_m"] = round(tkv_exact / (height_cm / 100.0), 2)
        return summary

    if preset == "hemorrhage":
        tokens = ("hemorrhage", "haemorrhage", "bleed", "hematoma", "ich")
        ids = _single_fallback_ids(
            structures,
            _matching_ids(structures, all_labels, lambda t: any(tok in t for tok in tokens)),
            preset,
        )
        present = {v for v in ids if v in by_label}
        if not present:
            return {
                "hemorrhage_volume_ml": 0.0,
                "foci_count": 0,
                "largest_focus_ml": 0.0,
                "abc2_volume_ml": 0.0,
                "abc2_vs_mask_diff_ml": 0.0,
            }
        # Measure every focus without capping so aggregate ABC/2 is never truncated.
        union = measure_label_union(loaded, present, per_component=True, max_components=None)
        assert union is not None
        whole, foci_count, largest_ml, foci = union
        assert foci is not None and foci
        exact_vol = whole["voxels"] * voxel_ml
        abc2_exact = sum(
            (comp["abc2"]["a_mm"] * comp["abc2"]["b_mm"] * comp["abc2"]["c_mm"]) / 2000.0
            for comp in foci
        )
        primary = foci[0]["abc2"]
        summary = {
            "hemorrhage_volume_ml": whole["volume_ml"],
            "foci_count": foci_count,
            "largest_focus_ml": largest_ml,
            "abc2_a_mm": primary["a_mm"],
            "abc2_b_mm": primary["b_mm"],
            "abc2_c_mm": primary["c_mm"],
            "abc2_slice_index": primary["slice_index"],
            "abc2_volume_ml": round(abc2_exact, 3),
            "abc2_vs_mask_diff_ml": round(abc2_exact - exact_vol, 3),
        }
        if whole["intensity"] is not None:
            summary["intensity_mean"] = whole["intensity"]["mean"]
            summary["intensity_median"] = whole["intensity"]["median"]
            summary["intensity_max"] = whole["intensity"]["max"]
        return summary

    if preset == "effusion":
        if any(row["name"] is None for row in structures):
            raise InvalidInputError(
                "Unnamed label(s) with preset='effusion' require model_id or labels to identify "
                "effusion and lung labels"
            )
        pleural_ids = _matching_ids(
            structures, all_labels, lambda t: "pleural" in t and "effusion" in t,
        )
        pericardial_ids = _matching_ids(
            structures, all_labels, lambda t: "pericardial" in t and "effusion" in t,
        )
        lung_ids = _matching_ids(
            structures, all_labels, lambda t: "lung" in t and "effusion" not in t,
        )
        right_ml, left_ml, midline_source = split_right_left_ml(loaded, pleural_ids, lung_ids)
        pleural_total = round(_exact_ml(pleural_ids), 3)
        pericardial_ml = round(_exact_ml(pericardial_ids), 3)
        return {
            "pleural_effusion_total_ml": pleural_total,
            "right_pleural_effusion_ml": right_ml,
            "left_pleural_effusion_ml": left_ml,
            "midline_source": midline_source,
            "pericardial_effusion_ml": pericardial_ml,
        }

    if preset == "spleen":
        ids = _single_fallback_ids(
            structures,
            _matching_ids(structures, all_labels, lambda t: "spleen" in t),
            preset,
        )
        present = {v for v in ids if v in by_label}
        if not present:
            return {"spleen_volume_ml": 0.0}
        if len(present) == 1:
            row = by_label[next(iter(present))]
            vol_ml = row["volume_ml"]
            rl, ap, si = row["extent_rl_mm"], row["extent_ap_mm"], row["extent_si_mm"]
            max_3d, ax_long = row["max_3d_diameter_mm"], row["axial_longest_diameter_mm"]
        else:
            union = measure_label_union(loaded, present)
            assert union is not None
            whole = union[0]
            vol_ml = whole["volume_ml"]
            rl, ap, si = whole["extent_rl_mm"], whole["extent_ap_mm"], whole["extent_si_mm"]
            max_3d, ax_long = whole["max_3d_diameter_mm"], whole["axial_longest_diameter_mm"]
        splenic_index = round(rl * ap * si / 1000.0, 2)
        return {
            "spleen_volume_ml": vol_ml,
            "craniocaudal_length_mm": si,
            "max_3d_diameter_mm": max_3d,
            "axial_longest_diameter_mm": ax_long,
            "splenic_index_cm3": splenic_index,
        }

    # preset == "liver"
    lesion_tokens = ("lesion", "tumor", "tumour", "cancer")
    generic_lesions = frozenset({"cancer", "tumor", "tumour", "lesion", "lesions"})
    hepatic_tokens = ("liver", "hepatic", "hcc")
    liver_ids = _single_fallback_ids(
        structures,
        _matching_ids(
            structures, all_labels,
            lambda t: "liver" in t and not any(tok in t for tok in (*lesion_tokens, "vessel")),
        ),
        preset,
    )
    lesion_ids = _matching_ids(
        structures, all_labels,
        lambda t: (
            t in generic_lesions
            or (any(h in t for h in hepatic_tokens) and any(tok in t for tok in lesion_tokens))
        ),
    )
    present_liver = {v for v in liver_ids if v in by_label}
    present_lesion = {v for v in lesion_ids if v in by_label}
    parenchyma_exact = _exact_ml(present_liver)
    lesion_exact = _exact_ml(present_lesion)
    all_present = present_liver | present_lesion
    if not all_present:
        summary = {"liver_volume_ml": 0.0}
        if lesion_ids:
            summary["lesion_volume_ml"] = 0.0
            summary["tumor_burden_percent"] = 0.0
        return summary
    if len(all_present) == 1:
        only = by_label[next(iter(all_present))]
        total_exact = only["voxels"] * voxel_ml
        total_ml, cc_mm = only["volume_ml"], only["extent_si_mm"]
    else:
        union = measure_label_union(loaded, all_present)
        assert union is not None
        whole = union[0]
        total_exact = whole["voxels"] * voxel_ml
        total_ml, cc_mm = whole["volume_ml"], whole["extent_si_mm"]
    summary = {
        "liver_volume_ml": total_ml,
        "craniocaudal_length_mm": cc_mm,
    }
    if lesion_ids:
        summary["liver_parenchyma_ml"] = round(parenchyma_exact, 3)
        summary["lesion_volume_ml"] = round(lesion_exact, 3)
        summary["tumor_burden_percent"] = (
            round(100.0 * lesion_exact / total_exact, 2) if total_exact > 0 else 0.0
        )
    return summary

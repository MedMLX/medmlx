"""Organ presets, label interpretation and derived measurements on an admitted grid."""

from __future__ import annotations

import re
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


def measurement_model(
    case: Mapping[str, JsonValue], preparation: Mapping[str, JsonValue],
) -> str | None:
    """Resolve model and preset independently, as in MeasureSession.run."""
    target = case.get("model_id")
    if target is None:
        target = preparation.get("model_id")
    if target is None and case.get("mask_path") is None:
        preset = case.get("preset")
        if preset is None:
            preset = preparation.get("preset")
        if isinstance(preset, str) and preset in PRESETS:
            return PRESETS[preset].default_model
    return target if isinstance(target, str) else None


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


def _require_target(
    preset: MeasurePreset,
    structures: Sequence[StructureMeasurement],
    all_labels: Mapping[int, str],
    target_ids: set[int],
) -> None:
    """Reject a mask whose labels cannot be tied to the preset's target structure.

    A target label declared by ``labels``, the model or its output but without voxels
    is a true zero, as is an empty mask with no label names. Voxels or declared names
    that never match the target (an unnamed label, a different organ or an unrecognized
    synonym) leave the target unidentified, and a 0 mL result would read as a measurement.
    """
    if not target_ids and (structures or any(value > 0 for value in all_labels)):
        raise InvalidInputError(
            f"No label in the mask matches preset={preset!r}; pass labels= or model_id= "
            "so the target structure can be identified"
        )


_GENERIC_PROMPT_NAME = re.compile(r"^(?:object|label)[ _-]?\d+$")
# Whole-word lesion vocabulary that keeps lesion labels out of organ volumes.
_LESION_WORDS = frozenset({
    "tumor", "tumour", "tumors", "tumours",
    "lesion", "lesions", "mass", "masses",
    "cancer", "cancers", "carcinoma", "carcinomas", "neoplasm", "neoplasms",
    "metastasis", "metastases", "mets", "nodule", "nodules",
    "hcc",
})
_LIVER_LESION_HOSTS = frozenset({"liver", "hepatic", "hepatocellular", "hcc"})
# Match the entire anatomical name. A label can mention an organ while
# describing a substructure or a combined class such as "prostate or uterus".
_PZ_NAMES = frozenset({"pz", "peripheral zone"})
_TZ_NAMES = frozenset({"tz", "transition zone", "transitional zone"})
_PROSTATE_ZONES = _PZ_NAMES | _TZ_NAMES | {"cg", "central gland", "central zone"}
_PROSTATE_WHOLE_NAMES = frozenset({
    "prostate", "prostate gland", "whole prostate", "whole prostate gland",
    "prostate whole", "prostate whole gland", "prostate parenchyma", "prostatic parenchyma",
})


def _has_lesion_word(norm_text: str) -> bool:
    return not _LESION_WORDS.isdisjoint(norm_text.split())


def _is_liver_lesion(norm_text: str, *, allow_bare: bool = False) -> bool:
    """Match a hepatic lesion name, or a bare lesion name when liver is declared."""
    tokens = set(norm_text.split())
    return _has_lesion_word(norm_text) and (
        not tokens.isdisjoint(_LIVER_LESION_HOSTS)
        or (allow_bare and tokens <= _LESION_WORDS)
    )


def _zone_name(text: str) -> str:
    return text.removeprefix("prostate ").removeprefix("prostatic ")


def _is_prostate_gland(norm_text: str) -> bool:
    return norm_text in _PROSTATE_WHOLE_NAMES or _zone_name(norm_text) in _PROSTATE_ZONES


def _is_prostate_lesion(norm_text: str) -> bool:
    """Match a prostate or prostatic-zone lesion without matching other organs."""
    if not _has_lesion_word(norm_text):
        return False
    host = " ".join(
        tok for tok in norm_text.split()
        if tok not in _LESION_WORDS and tok not in {"left", "right"} and not tok.isdigit()
    )
    return _is_prostate_gland(host) or host in {"prostatic", "peripheral", "transition"}


def _kidney_name(norm_text: str) -> str:
    return " ".join(word for word in norm_text.split() if word not in {"left", "right"})


def _is_kidney_parenchyma(norm_text: str) -> bool:
    return _kidney_name(norm_text) in {
        "kidney", "whole kidney", "kidney parenchyma", "renal parenchyma",
    } or norm_text in {"kidneys", "whole kidneys", "bilateral kidneys", "both kidneys"}


def _is_kidney_cyst(norm_text: str) -> bool:
    return _kidney_name(norm_text) in {"kidney cyst", "kidney cysts", "renal cyst", "renal cysts"}


def _is_generic_prompt_name(name: str | None) -> bool:
    if name is None:
        return True
    norm = _norm(name)
    return norm in {"target", "foreground", "object", "label"} or bool(
        _GENERIC_PROMPT_NAME.match(norm)
    )


def _single_fallback_ids(
    structures: Sequence[StructureMeasurement], matched: set[int], preset: MeasurePreset,
) -> set[int]:
    if matched or not PRESETS[preset].single_structure_fallback:
        return matched
    if len(structures) == 1 and _is_generic_prompt_name(structures[0]["name"]):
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
        ids = _single_fallback_ids(
            structures,
            _matching_ids(structures, all_labels, _is_prostate_gland),
            preset,
        )
        _require_target(preset, structures, all_labels, ids)
        present = {label for label in ids if label in by_label}
        if not present:
            # A model may declare both a gland and an ambiguous pelvic class.
            # Voxels in the latter alone do not establish a measured zero.
            names = (_norm(row["name"]) for row in structures)
            if any("prostate" in name and not _is_prostate_lesion(name) for name in names):
                raise InvalidInputError(
                    "Ambiguous prostate label. Pass labels= to identify the gland explicitly"
                )
            summary: dict[str, JsonValue] = {"prostate_volume_ml": 0.0}
            if psa is not None:
                summary["psa_ng_ml"] = psa
                summary["psa_density_ng_ml2"] = None
            return summary
        # Lesion labels lie inside the gland, so they join its volume only when a gland
        # or zone label is present; a lesion alone never yields a gland volume.
        present |= {
            label for label in _matching_ids(structures, all_labels, _is_prostate_lesion)
            if label in by_label
        }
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
        pz_ids = _matching_ids(structures, all_labels, lambda t: _zone_name(t) in _PZ_NAMES)
        tz_ids = _matching_ids(structures, all_labels, lambda t: _zone_name(t) in _TZ_NAMES)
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
        par = _matching_ids(structures, all_labels, _is_kidney_parenchyma)
        cysts = _matching_ids(structures, all_labels, _is_kidney_cyst)
        if not (par or cysts) and len(structures) == 1 and _is_generic_prompt_name(
            structures[0]["name"],
        ):
            par = {structures[0]["label"]}
        _require_target(preset, structures, all_labels, par | cysts)
        sides = {
            side: _matching_ids(
                structures, all_labels, lambda t, key=side: key in t.split(),
            ) & (par | cysts)
            for side in ("right", "left")
        }
        if sides["right"] & sides["left"]:
            raise InvalidInputError("A kidney label cannot identify both right and left")
        # A fragmented unilateral kidney can have two widely separated components.
        # Only explicit labels establish laterality. Include each voxel just once.
        unsided = (par | cysts) - sides["right"] - sides["left"]
        any_unsided = bool(unsided & by_label.keys())
        tkv = _exact_ml(par | cysts) if par else None
        summary = {"total_kidney_volume_ml": None if tkv is None else round(tkv, 3)}
        if unsided:
            summary["lateralization_method"] = "unavailable"
        if cysts:
            summary["total_cyst_volume_ml"] = round(_exact_ml(cysts), 3)
        for side, side_labels in sides.items():
            side_par, side_cysts = side_labels & par, side_labels & cysts
            complete = bool(side_par) and not any_unsided
            prefix = f"{side}_kidney"
            summary[f"{prefix}_ml"] = round(_exact_ml(side_labels), 3) if complete else None
            if cysts:
                summary[f"{prefix}_parenchyma_ml"] = (
                    round(_exact_ml(side_par), 3)
                    if side_par and not (unsided & par & by_label.keys()) else None
                )
                summary[f"{prefix}_cyst_ml"] = (
                    round(_exact_ml(side_cysts), 3)
                    if side_cysts and not (unsided & cysts & by_label.keys()) else None
                )
            present = side_labels & by_label.keys()
            cc = diameter = None
            if complete and present:
                if len(present) == 1:
                    row = by_label[next(iter(present))]
                    cc, diameter = row["extent_si_mm"], row["max_3d_diameter_mm"]
                else:
                    union = measure_label_union(loaded, present)
                    assert union is not None
                    cc, diameter = union[0]["extent_si_mm"], union[0]["max_3d_diameter_mm"]
            summary[f"{prefix}_cc_length_mm"] = cc
            summary[f"{prefix}_max_diameter_mm"] = diameter
        if height_cm is not None and tkv is not None:
            summary["height_cm"] = height_cm
            summary["height_adjusted_tkv_ml_per_m"] = round(tkv / (height_cm / 100.0), 2)
        return summary

    if preset == "hemorrhage":
        tokens = ("hemorrhage", "haemorrhage", "bleed", "hematoma", "haematoma")
        ids = _single_fallback_ids(
            structures,
            _matching_ids(
                structures,
                all_labels,
                lambda t: "ich" in t.split() or any(tok in t for tok in tokens),
            ),
            preset,
        )
        _require_target(preset, structures, all_labels, ids)
        present = {v for v in ids if v in by_label}
        if not present:
            return {
                "hemorrhage_volume_ml": 0.0,
                "foci_count": 0,
                "largest_focus_ml": 0.0,
                "abc2_volume_ml": 0.0,
                "abc2_vs_mask_diff_ml": 0.0,
            }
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
        _require_target(preset, structures, all_labels, pleural_ids | pericardial_ids)
        right_ml, left_ml, midline_source = split_right_left_ml(loaded, pleural_ids, lung_ids)
        return {
            "pleural_effusion_total_ml": round(_exact_ml(pleural_ids), 3) if pleural_ids else None,
            "right_pleural_effusion_ml": right_ml if pleural_ids else None,
            "left_pleural_effusion_ml": left_ml if pleural_ids else None,
            "midline_source": midline_source if pleural_ids else None,
            "pericardial_effusion_ml": (
                round(_exact_ml(pericardial_ids), 3) if pericardial_ids else None
            ),
        }

    if preset == "spleen":
        ids = _single_fallback_ids(
            structures,
            _matching_ids(structures, all_labels, lambda t: t in {
                "spleen", "splenic parenchyma", "spleen upper", "spleen lower",
            }),
            preset,
        )
        _require_target(preset, structures, all_labels, ids)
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
    liver_ids = _single_fallback_ids(
        structures,
        _matching_ids(
            structures, all_labels,
            lambda t: t in {"liver", "liver parenchyma", "hepatic parenchyma", "whole liver"},
        ),
        preset,
    )
    # Bare lesion names ("cancer", "tumor") only bind to liver when a liver
    # parenchyma label is declared; other organ vocabularies must never match.
    lesion_ids = _matching_ids(
        structures, all_labels,
        lambda t: _is_liver_lesion(t, allow_bare=bool(liver_ids)),
    )
    _require_target(preset, structures, all_labels, liver_ids | lesion_ids)
    present_liver = {v for v in liver_ids if v in by_label}
    present_lesion = {v for v in lesion_ids if v in by_label}
    parenchyma_exact = _exact_ml(present_liver)
    lesion_exact = _exact_ml(present_lesion)
    all_present = present_liver | present_lesion
    if (lesion_ids and not liver_ids) or (present_lesion and not present_liver):
        return {
            "liver_volume_ml": None,
            "liver_parenchyma_ml": None,
            "lesion_volume_ml": round(lesion_exact, 3),
            "tumor_burden_percent": None,
        }
    if not all_present:
        summary = {"liver_volume_ml": 0.0}
        if lesion_ids:
            summary["lesion_volume_ml"] = 0.0
            summary["tumor_burden_percent"] = None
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
            round(100.0 * lesion_exact / total_exact, 2) if total_exact > 0 else None
        )
    return summary

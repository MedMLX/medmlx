"""Export 3D NIfTI segmentation masks as DICOM Segmentation (SEG) objects.

This module writes classic bit-packed ``BINARY`` DICOM SEG files using
``highdicom`` without decoding source DICOM pixel data and without resampling
the mask. The NIfTI mask must match the source DICOM series voxel-for-voxel in
physical space across every slice's corners; axis permutations, flips, and
non-monotonic enhanced frame orders are aligned losslessly.

When every slice in a multi-slice source series omits ``SliceThickness``, the
exporter populates the in-memory dataset with the verified perpendicular slice
spacing because ``highdicom`` requires the attribute. Standalone masks without a
``model_id`` or run job default to ``MANUAL`` segmentation provenance so
unverified masks are never attributed to AI; exports linked to a model or run
default to ``AUTOMATIC``.

Install ``medmlx[dicom]`` or ``medmlx[all]`` for ``highdicom``, ``pydicom``,
``SimpleITK``, and ``nibabel``.
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, cast

from medmlx_core.files import publish_new

from medmlx import outputs
from medmlx.payloads import (
    ExportedDicomSeg,
    ExportedSegment,
    OutputNamesFrom,
    SegmentAlgorithmType,
)

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray
    from pydicom.dataset import Dataset, FileDataset

_GRID_ATOL_MM = 1e-5
_SLICE_POS_TOL_MM = 0.001
_PERM_ATOL = 1e-4
_ORIGIN_IDX_ATOL = 1e-3
_CORNER_TOL_MM = 0.01
_LO_MAX_LENGTH = 64
_CONTENT_LABEL = "MEDMLX_SEG"
_DCM_ARTIFICIAL_INTELLIGENCE = ("123110", "DCM", "Artificial Intelligence")
_ALGORITHM_TYPES: frozenset[str] = frozenset({"AUTOMATIC", "SEMIAUTOMATIC", "MANUAL"})

# Verified SNOMED CT (SCT) category, property type, and laterality codes.
_CAT_STRUCTURE = ("91723000", "Anatomical Structure")
_CAT_ORGAN = ("91772007", "Organ")
_CAT_TISSUE = ("85756007", "Tissue")
_CAT_ABNORMAL = ("49755003", "Morphologically Abnormal Structure")

_LAT_LEFT = ("7771000", "Left")
_LAT_RIGHT = ("24028007", "Right")
_LAT_BILATERAL = ("51440002", "Bilateral")

_VERTEBRA_RE = re.compile(r"(?:c[1-7]|t(?:[1-9]|1[0-2])|l[1-5]|s1)")

type _CodePair = tuple[str, str]
type _LabelSemantics = tuple[_CodePair, _CodePair, _CodePair | None]


class EmptyMaskError(ValueError):
    """Raised when a segmentation mask has no foreground voxels to export."""


@dataclass(frozen=True, slots=True)
class _SourceStack:
    """Validated metadata-only DICOM image series in spatially sorted slice order."""

    datasets: list[FileDataset]
    study_uid: str
    series_uid: str
    frame_of_reference_uid: str
    rows: int
    cols: int
    num_slices: int
    # Spatially ordered arrays (index s corresponds to source frame frame_order[s]).
    positions_lps: NDArray[np.float64]
    row_steps_lps: NDArray[np.float64]
    col_steps_lps: NDArray[np.float64]
    slice_step_lps: NDArray[np.float64] | None
    slice_thickness_mm: float
    frame_order: NDArray[np.intp]
    series_number: int


def resolve_output_path(path: str | Path, root: str | Path | None) -> Path:
    """Resolve an output destination without following a final symlink component.

    Raises:
        ValueError: The destination has no final file component.
        FileExistsError: Any directory entry (including a dangling symlink) already exists.
    """
    raw = Path(path).expanduser()
    if not raw.is_absolute() and root is not None:
        raw = Path(root).expanduser() / raw
    name = raw.name
    if not name or name in {".", ".."}:
        raise ValueError(f"Invalid output path: {path}")
    parent = raw.parent.resolve()
    target = parent / name
    try:
        os.lstat(target)
    except FileNotFoundError:
        return target
    raise FileExistsError(target)


def _package_version() -> str:
    try:
        return version("medmlx")
    except PackageNotFoundError:
        return "0.0.0"


def _sanitize_lo(text: str | None, fallback: str) -> str:
    """Normalize text for DICOM LO VR (<= 64 chars, no control chars or backslashes)."""
    if not text:
        return fallback
    cleaned = "".join(" " if ord(ch) < 32 or ord(ch) == 127 or ch == "\\" else ch for ch in text)
    collapsed = " ".join(cleaned.split())
    if not collapsed:
        return fallback
    return collapsed[:_LO_MAX_LENGTH].rstrip() or fallback


def _validate_algorithm_type(
    algorithm_type: str | None, *, has_algorithm: bool,
) -> SegmentAlgorithmType:
    if algorithm_type is None:
        return "AUTOMATIC" if has_algorithm else "MANUAL"
    normalized = algorithm_type.strip().upper()
    if normalized not in _ALGORITHM_TYPES:
        choices = ", ".join(sorted(_ALGORITHM_TYPES))
        raise ValueError(f"Unsupported algorithm_type {algorithm_type!r}; choose one of {choices}")
    return cast(SegmentAlgorithmType, normalized)


def _classify_label(name: str | None) -> _LabelSemantics:
    """Map a segmentation label name to conservative SNOMED CT category, type, and laterality."""
    if not name:
        return (_CAT_STRUCTURE, _CAT_STRUCTURE, None)
    tokens = re.findall(r"[a-z0-9]+", name.casefold())
    if not tokens:
        return (_CAT_STRUCTURE, _CAT_STRUCTURE, None)
    words = set(tokens)

    laterality: _CodePair | None = None
    if "bilateral" in words:
        laterality = _LAT_BILATERAL
    elif "left" in words and "right" not in words:
        laterality = _LAT_LEFT
    elif "right" in words and "left" not in words:
        laterality = _LAT_RIGHT

    # Pathology is checked first so findings such as liver_tumor or kidney_cyst_left
    # receive abnormal-structure codes rather than normal organ codes.
    if "pericardial" in words and "effusion" in words:
        return (_CAT_ABNORMAL, ("373945007", "Pericardial effusion"), None)
    if "pleural" in words and "effusion" in words:
        return (_CAT_ABNORMAL, ("60046008", "Pleural effusion"), laterality)
    if words & {
        "hemorrhage", "haemorrhage", "hematoma", "haematoma", "bleed", "bleeding",
        "ich", "ivh", "sdh", "edh", "sah",
    }:
        return (_CAT_ABNORMAL, ("50960005", "Hemorrhage"), laterality)
    if words & {"edema", "oedema"}:
        return (_CAT_ABNORMAL, ("79654002", "Edema"), laterality)
    if words & {"cyst", "cysts"}:
        return (_CAT_ABNORMAL, ("367643001", "Cyst"), laterality)
    if words & {"nodule", "nodules"}:
        return (_CAT_ABNORMAL, ("27925004", "Nodule"), laterality)
    if words & {
        "tumor", "tumour", "tumors", "tumours", "cancer", "carcinoma", "adenocarcinoma",
        "adenocarcinomas", "hcc", "pdac", "gbm", "glioma", "metastasis", "metastases",
        "sarcoma", "melanoma", "lymphoma",
    }:
        return (_CAT_ABNORMAL, ("108369006", "Tumor"), laterality)
    if words & {"neoplasm", "neoplasms"}:
        return (_CAT_ABNORMAL, ("108369006", "Neoplasm"), laterality)
    if words & {"mass", "masses"}:
        return (_CAT_ABNORMAL, ("4147007", "Mass"), laterality)
    if words & {"lesion", "lesions"}:
        return (_CAT_ABNORMAL, ("52988006", "Lesion"), laterality)
    if words & {
        "abnormality", "abnormalities", "infiltrate", "infiltrates",
        "consolidation", "consolidations",
    }:
        return (_CAT_ABNORMAL, ("49755003", "Morphologically Abnormal Structure"), laterality)

    # Compound labels joined with "and" (e.g. portal_vein_and_splenic_vein) fall back
    # to a broader valid parent concept rather than dropping one of the combined structures.
    if "and" in words:
        if words & {"vein", "veins", "venous"} and not words & {"artery", "arteries"}:
            return (_CAT_STRUCTURE, ("29092000", "Vein"), laterality)
        if words & {"artery", "arteries"} and not words & {"vein", "veins", "venous"}:
            return (_CAT_STRUCTURE, ("51114001", "Artery"), laterality)
        if words & {"vessel", "vessels", "vascular", "vein", "veins", "artery", "arteries"}:
            return (_CAT_STRUCTURE, ("59820001", "Blood Vessel"), laterality)
        return (_CAT_STRUCTURE, _CAT_STRUCTURE, laterality)

    # Cerebral ventricles must precede cardiac ventricles so brain/ventricle labels stay cerebral.
    if words & {"ventricle", "ventricles"} and not (words & {"heart", "cardiac", "myocardium"}):
        if words & {"third", "3rd"}:
            return (_CAT_STRUCTURE, ("49841001", "Third ventricle"), None)
        if words & {"fourth", "4th"}:
            return (_CAT_STRUCTURE, ("35918002", "Fourth Ventricle"), None)
        if words & {
            "lateral", "horn", "horns", "trigone", "frontal", "occipital", "temporal", "body",
        }:
            return (_CAT_STRUCTURE, ("66720007", "Lateral Ventricle"), laterality)
        if words & {"cerebral", "brain"}:
            return (_CAT_STRUCTURE, ("35764002", "Brain ventricle"), laterality)

    # Cardiac chambers and myocardium encode sidedness in their anatomy rather than as
    # paired-organ laterality modifiers.
    if words & {"myocardium", "myo"} or ("cardiac" in words and "muscle" in words):
        return (_CAT_TISSUE, ("122448007", "Cardiac muscle"), None)
    if "lv" in words or ("left" in words and words & {"ventricle", "ventricular"}):
        return (_CAT_STRUCTURE, ("87878005", "Left ventricle"), None)
    if "rv" in words or ("right" in words and words & {"ventricle", "ventricular"}):
        return (_CAT_STRUCTURE, ("53085002", "Right ventricle"), None)
    if "la" in words or ("left" in words and words & {"atrium", "atrial"}):
        return (_CAT_STRUCTURE, ("82471001", "Left atrium"), None)
    if "ra" in words or ("right" in words and words & {"atrium", "atrial"}):
        return (_CAT_STRUCTURE, ("73829009", "Right atrium"), None)
    if "ventricle" in words:
        return (_CAT_STRUCTURE, ("21814001", "Ventricle"), None)
    if "atrium" in words:
        return (_CAT_STRUCTURE, ("59652004", "Atrium"), None)

    # Vessels precede bones and organs so iliac_artery or pulmonary_artery stay vascular.
    if words & {"aorta", "aortic"}:
        return (_CAT_STRUCTURE, ("15825003", "Aorta"), None)
    if "portal" in words and words & {"vein", "venous"}:
        return (_CAT_STRUCTURE, ("32764006", "Portal vein"), None)
    if ("inferior" in words and {"vena", "cava"} <= words) or "ivc" in words:
        return (_CAT_STRUCTURE, ("64131007", "Inferior vena cava"), None)
    if ("superior" in words and {"vena", "cava"} <= words) or "svc" in words:
        return (_CAT_STRUCTURE, ("48345005", "Superior vena cava"), None)
    if "pulmonary" in words and words & {"artery", "arteries"}:
        return (_CAT_STRUCTURE, ("81040000", "Pulmonary artery"), laterality)
    if words & {"vein", "veins", "azygos", "vena"}:
        return (_CAT_STRUCTURE, ("29092000", "Vein"), laterality)
    if words & {
        "artery", "arteries", "carotid", "coronary", "celiac", "subclavian", "brachiocephalic",
    }:
        return (_CAT_STRUCTURE, ("51114001", "Artery"), laterality)
    if words & {"vessel", "vessels", "vascular"}:
        return (_CAT_STRUCTURE, ("59820001", "Blood Vessel"), laterality)

    # Organs and anatomical structures.
    if words & {"liver", "hepatic", "couinaud"}:
        return (_CAT_ORGAN, ("10200004", "Liver"), laterality)
    if words & {"spleen", "splenic"}:
        return (_CAT_ORGAN, ("78961009", "Spleen"), None)
    if words & {"kidney", "kidneys", "renal"}:
        return (_CAT_ORGAN, ("64033007", "Kidney"), laterality)
    if words & {"prostate", "prostatic", "pz", "tz"}:
        return (_CAT_ORGAN, ("41216001", "Prostate"), None)
    if words & {"pancreas", "pancreatic"}:
        return (_CAT_ORGAN, ("15776009", "Pancreas"), None)
    if words & {"stomach", "gastric"}:
        return (_CAT_ORGAN, ("69695003", "Stomach"), None)
    if "gallbladder" in words:
        return (_CAT_ORGAN, ("28231008", "Gallbladder"), None)
    if "adrenal" in words:
        return (_CAT_ORGAN, ("23451007", "Adrenal gland"), laterality)
    if "bladder" in words:
        return (_CAT_ORGAN, ("89837001", "Bladder"), None)
    if "thyroid" in words:
        return (_CAT_ORGAN, ("69748006", "Thyroid"), laterality)
    if words & {"lung", "lungs", "pulmonary"}:
        return (_CAT_ORGAN, ("39607008", "Lung"), laterality)
    if words & {"heart", "cardiac"}:
        return (_CAT_ORGAN, ("80891009", "Heart"), None)
    if words & {"esophagus", "oesophagus"}:
        return (_CAT_ORGAN, ("32849002", "Esophagus"), None)
    if "trachea" in words:
        return (_CAT_STRUCTURE, ("44567001", "Trachea"), None)
    if "rectum" in words:
        return (_CAT_ORGAN, ("34402009", "Rectum"), None)
    if "colon" in words:
        return (_CAT_ORGAN, ("71854001", "Colon"), None)
    if "large" in words and words & {"bowel", "intestine"}:
        return (_CAT_ORGAN, ("14742008", "Large intestine"), None)
    if "duodenum" in words:
        return (_CAT_ORGAN, ("38848004", "Duodenum"), None)
    if "small" in words and words & {"bowel", "intestine"}:
        return (_CAT_ORGAN, ("30315005", "Small intestine"), None)
    if "breast" in words:
        return (_CAT_ORGAN, ("76752008", "Breast"), laterality)
    if "spinal" in words and "cord" in words:
        return (_CAT_STRUCTURE, ("2748008", "Spinal cord"), None)
    if words & {
        "brain", "cerebrum", "cerebellum", "hippocampus", "cortex", "amygdala",
        "thalamus", "caudate", "putamen", "pallidum", "brainstem",
    }:
        return (_CAT_ORGAN, ("12738006", "Brain"), laterality)
    if words & {"skull", "cranium"}:
        return (_CAT_STRUCTURE, ("89546000", "Skull"), None)
    if "sacrum" in words:
        return (_CAT_STRUCTURE, ("54735007", "Sacrum"), None)
    if "spine" in words or ({"vertebral", "column"} <= words):
        return (_CAT_STRUCTURE, ("421060004", "Spine"), None)
    if words & {"vertebra", "vertebrae"} or any(_VERTEBRA_RE.fullmatch(token) for token in tokens):
        return (_CAT_STRUCTURE, ("51282000", "Vertebra"), None)
    if words & {"rib", "ribs"}:
        return (_CAT_STRUCTURE, ("113197003", "Rib"), laterality)
    if "sternum" in words:
        return (_CAT_STRUCTURE, ("56873002", "Sternum"), None)
    if "femur" in words:
        return (_CAT_STRUCTURE, ("71341001", "Femur"), laterality)
    if "pelvis" in words:
        return (_CAT_STRUCTURE, ("816092008", "Pelvis"), laterality)
    if words & {"hip", "iliac"}:
        return (_CAT_STRUCTURE, ("29836001", "Hip"), laterality)
    if "humerus" in words:
        return (_CAT_STRUCTURE, ("85050009", "Humerus"), laterality)
    if "scapula" in words:
        return (_CAT_STRUCTURE, ("79601000", "Scapula"), laterality)
    if "clavicle" in words:
        return (_CAT_STRUCTURE, ("51299004", "Clavicle"), laterality)
    if words & {
        "muscle", "muscles", "gluteus", "iliopsoas", "autochthon", "psoas", "pectoralis",
    }:
        return (_CAT_TISSUE, ("71616004", "Muscle"), laterality)
    if words & {"fat", "adipose", "sat", "vat"}:
        return (_CAT_TISSUE, ("55603005", "Fat"), laterality)
    if words & {"cartilage", "cartilages"}:
        return (_CAT_TISSUE, ("309312004", "Cartilage"), laterality)
    if words & {"bone", "bones", "skeleton", "costal"}:
        return (_CAT_TISSUE, ("272673000", "Bone"), laterality)
    return (_CAT_STRUCTURE, _CAT_STRUCTURE, laterality)


def _uid_tag(dataset: Dataset, key: str) -> str:
    raw = dataset.get(key)
    text = "" if raw is None else str(raw).strip()
    if not text:
        raise ValueError(f"Source DICOM is missing required {key}")
    return text


def _positive_int_tag(dataset: Dataset, key: str, *, default: int | None = None) -> int:
    raw = dataset.get(key)
    if raw is None or not str(raw).strip():
        if default is not None:
            return default
        raise ValueError(f"Source DICOM is missing {key}")
    try:
        value = int(str(raw).strip())
    except ValueError as error:
        raise ValueError(f"Source DICOM has invalid {key}") from error
    if value <= 0:
        raise ValueError(f"Source DICOM has invalid {key}")
    return value


def _positive_float_tag(dataset: Dataset, key: str) -> float | None:
    raw = dataset.get(key)
    if raw is None or not str(raw).strip():
        return None
    try:
        value = float(str(raw).strip())
    except ValueError:
        return None
    return value if math.isfinite(value) and value > 0 else None


def _float_vector(dataset: Dataset, key: str, size: int) -> NDArray[np.float64]:
    import numpy as np

    raw = dataset.get(key)
    if raw is None:
        raise ValueError(f"Source DICOM is missing {key}")
    try:
        values = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Source DICOM has invalid {key}") from error
    if values.shape != (size,) or not np.isfinite(values).all():
        raise ValueError(f"Source DICOM has invalid {key}")
    return values


def _sequence_first(dataset: Dataset, key: str) -> Dataset | None:
    items = cast("Sequence[Dataset]", dataset.get(key, ()))
    return items[0] if items else None


def _validate_slice_progression(
    positions: NDArray[np.float64],
    row_cos: NDArray[np.float64],
    col_cos: NDArray[np.float64],
) -> tuple[NDArray[np.float64], float]:
    """Verify strictly monotonic, uniform slice positions and return ``(step_lps, normal_mm)``."""
    import numpy as np

    count = positions.shape[0]
    normal = np.cross(row_cos, col_cos)
    normal /= float(np.linalg.norm(normal))
    projections = positions @ normal
    diffs = np.diff(projections)
    if not np.isfinite(diffs).all() or np.any(np.abs(diffs) < _GRID_ATOL_MM):
        raise ValueError("Source DICOM series has repeated or overlapping slice locations")
    if not (bool(np.all(diffs > 0)) or bool(np.all(diffs < 0))):
        raise ValueError("Source DICOM slice positions are not strictly monotonic along the normal")
    step = (positions[-1] - positions[0]) / float(count - 1)
    distance = abs(float(normal @ step))
    if not math.isfinite(distance) or distance < _GRID_ATOL_MM:
        raise ValueError("Source DICOM series has repeated or overlapping slice locations")
    expected = positions[0] + np.arange(count, dtype=np.float64)[:, None] * step
    max_shift = float(np.max(np.linalg.norm(positions - expected, axis=1)))
    if not math.isfinite(max_shift) or max_shift > _SLICE_POS_TOL_MM:
        raise ValueError(
            f"Source DICOM slice positions deviate from uniform spacing by {max_shift:g} mm; "
            "DICOM SEG export requires uniform slice spacing matching the NIfTI grid"
        )
    return step, distance


def _format_ds(value: float) -> str:
    """Format a positive float for DICOM DS VR (<= 16 characters)."""
    return f"{value:.6g}"


def _series_number(dataset: Dataset) -> int:
    raw = dataset.get("SeriesNumber")
    if raw is not None and str(raw).strip():
        try:
            num = int(str(raw).strip())
        except ValueError:
            return 1000
        if 0 <= num <= 999_000:
            return num + 1000
    return 1000


def _resolve_thickness(
    containers: Sequence[Dataset], *, fallback_spacing_mm: float | None,
) -> float:
    """Validate SliceThickness consistency across containers and populate missing entries."""
    declared: list[float] = []
    for item in containers:
        value = _positive_float_tag(item, "SliceThickness")
        if value is not None:
            declared.append(value)
    if declared:
        ref = declared[0]
        if any(abs(value - ref) > _GRID_ATOL_MM for value in declared[1:]):
            raise ValueError("Source DICOM SliceThickness varies across slices")
        thickness = ref
    elif fallback_spacing_mm is not None:
        thickness = fallback_spacing_mm
    else:
        raise ValueError("Single-slice source DICOM is missing SliceThickness")
    formatted = _format_ds(thickness)
    for item in containers:
        if _positive_float_tag(item, "SliceThickness") is None:
            item.SliceThickness = formatted
    return thickness


def _check_enhanced_single_volume(per_frame: Sequence[Dataset]) -> None:
    """Reject enhanced multi-frame DICOMs that mix temporal, stack, echo, or diffusion phases."""
    seen: dict[str, set[str]] = {
        "TemporalPositionIndex": set(),
        "StackID": set(),
        "InConcatenationNumber": set(),
        "EffectiveEchoTime": set(),
        "DiffusionBValue": set(),
        "NominalCardiacTriggerDelayTime": set(),
    }
    for group in per_frame:
        content = _sequence_first(group, "FrameContentSequence")
        if content is not None:
            for key in ("TemporalPositionIndex", "StackID", "InConcatenationNumber"):
                raw = content.get(key)
                if raw is not None and str(raw).strip():
                    seen[key].add(str(raw).strip())
        for seq_key, tag_key in (
            ("MREchoSequence", "EffectiveEchoTime"),
            ("MRDiffusionSequence", "DiffusionBValue"),
            ("CardiacSynchronizationSequence", "NominalCardiacTriggerDelayTime"),
        ):
            item = _sequence_first(group, seq_key)
            if item is not None:
                raw = item.get(tag_key)
                if raw is not None and str(raw).strip():
                    seen[tag_key].add(str(raw).strip())
    varying = [key for key, values in seen.items() if len(values) > 1]
    if varying:
        joined = ", ".join(varying)
        raise ValueError(
            f"Enhanced DICOM combines multiple nonspatial acquisitions ({joined}); "
            "export requires a single 3D volume"
        )


def _load_source_stack(folder: Path, series_uid: str | None) -> _SourceStack:
    """Read metadata-only headers for one bounded DICOM series and validate geometry."""
    import numpy as np

    try:
        from pydicom.errors import InvalidDicomError
        from pydicom.filereader import dcmread
    except ImportError as error:
        raise ImportError("pydicom is required; install medmlx[dicom]") from error

    selected_uid, files, _info, _ordered = outputs.select_dicom_series(folder, series_uid)
    datasets: list[FileDataset] = []
    for name in files:
        try:
            datasets.append(dcmread(name, stop_before_pixels=True))
        except InvalidDicomError as error:
            raise ValueError(f"Cannot read DICOM header: {name}") from error

    frame_counts = [_positive_int_tag(ds, "NumberOfFrames", default=1) for ds in datasets]
    if len(datasets) > 1 and any(count > 1 for count in frame_counts):
        raise ValueError(
            "Multi-instance multi-frame DICOM series are not supported for DICOM SEG export"
        )

    first = datasets[0]
    study_uid = _uid_tag(first, "StudyInstanceUID")
    if _uid_tag(first, "SeriesInstanceUID") != selected_uid:
        raise ValueError(f"Source DICOM SeriesInstanceUID does not match {selected_uid}")
    frame_of_reference_uid = _uid_tag(first, "FrameOfReferenceUID")
    rows = _positive_int_tag(first, "Rows")
    cols = _positive_int_tag(first, "Columns")
    if rows > outputs.MAX_SPATIAL_AXIS or cols > outputs.MAX_SPATIAL_AXIS:
        raise ValueError(
            f"DICOM spatial axes are limited to {outputs.MAX_SPATIAL_AXIS}; got {rows}x{cols}"
        )

    is_enhanced = len(datasets) == 1 and (
        frame_counts[0] > 1
        or "PerFrameFunctionalGroupsSequence" in first
        or "SharedFunctionalGroupsSequence" in first
    )
    if is_enhanced:
        num_frames = frame_counts[0]
        if num_frames > outputs.MAX_DICOM_FILES:
            raise ValueError(
                f"Enhanced multi-frame DICOMs are limited to {outputs.MAX_DICOM_FILES} frames; "
                f"got {num_frames}"
            )
        _uid_tag(first, "SOPInstanceUID")
        if num_frames * rows * cols * 2 > outputs.MAX_DECODED_BYTES:
            raise ValueError(
                f"DICOM series grid ({num_frames}x{rows}x{cols}) exceeds decoded memory limit"
            )
        shared = _sequence_first(first, "SharedFunctionalGroupsSequence")
        per_frame = cast("Sequence[Dataset]", first.get("PerFrameFunctionalGroupsSequence", ()))
        if len(per_frame) != num_frames:
            raise ValueError(
                "Enhanced DICOM requires PerFrameFunctionalGroupsSequence matching NumberOfFrames"
            )
        if num_frames > 1:
            _check_enhanced_single_volume(per_frame)
        shared_pm = _sequence_first(shared, "PixelMeasuresSequence") if shared is not None else None
        shared_po = (
            _sequence_first(shared, "PlaneOrientationSequence") if shared is not None else None
        )
        pos_list: list[NDArray[np.float64]] = []
        row_step_list: list[NDArray[np.float64]] = []
        col_step_list: list[NDArray[np.float64]] = []
        pm_items: list[Dataset] = []
        if shared_pm is not None:
            pm_items.append(shared_pm)
        ref_spacing: NDArray[np.float64] | None = None
        ref_iop: NDArray[np.float64] | None = None
        for group in per_frame:
            pp = _sequence_first(group, "PlanePositionSequence")
            if pp is None:
                raise ValueError(
                    "Enhanced DICOM frame is missing PlanePositionSequence"
                )
            pos_list.append(_float_vector(pp, "ImagePositionPatient", 3))
            pm = _sequence_first(group, "PixelMeasuresSequence") or shared_pm
            if pm is None:
                raise ValueError("Enhanced DICOM is missing PixelMeasuresSequence")
            if pm is not shared_pm:
                pm_items.append(pm)
            spacing = _float_vector(pm, "PixelSpacing", 2)
            if np.any(spacing <= 0):
                raise ValueError("Source DICOM has non-positive PixelSpacing")
            po = _sequence_first(group, "PlaneOrientationSequence") or shared_po
            if po is None:
                raise ValueError("Enhanced DICOM is missing PlaneOrientationSequence")
            iop = _float_vector(po, "ImageOrientationPatient", 6)
            direction = iop.reshape(2, 3)
            if not np.allclose(direction @ direction.T, np.eye(2), atol=_GRID_ATOL_MM, rtol=0):
                raise ValueError("Source DICOM has non-orthonormal ImageOrientationPatient")
            if ref_spacing is None:
                ref_spacing, ref_iop = spacing, iop
            elif (
                not np.allclose(ref_spacing, spacing, atol=_GRID_ATOL_MM, rtol=0)
                or not np.allclose(
                    cast("NDArray[np.float64]", ref_iop), iop, atol=_GRID_ATOL_MM, rtol=0,
                )
            ):
                raise ValueError(
                    "Enhanced DICOM PixelSpacing or ImageOrientationPatient varies across frames"
                )
            row_step_list.append(iop[3:6] * float(spacing[0]))
            col_step_list.append(iop[:3] * float(spacing[1]))
        assert ref_spacing is not None and ref_iop is not None
        raw_positions = np.stack(pos_list, axis=0)
        raw_row_steps = np.stack(row_step_list, axis=0)
        raw_col_steps = np.stack(col_step_list, axis=0)
        row_cos = ref_iop[:3]
        col_cos = ref_iop[3:6]
        if num_frames >= 2:
            normal = np.cross(row_cos, col_cos)
            normal /= float(np.linalg.norm(normal))
            order = np.argsort(raw_positions @ normal, kind="mergesort")
            sorted_positions = raw_positions[order]
            sorted_row_steps = raw_row_steps[order]
            sorted_col_steps = raw_col_steps[order]
            step, distance = _validate_slice_progression(sorted_positions, row_cos, col_cos)
            thickness = _resolve_thickness(pm_items, fallback_spacing_mm=distance)
        else:
            order = np.arange(1, dtype=np.intp)
            sorted_positions = raw_positions
            sorted_row_steps = raw_row_steps
            sorted_col_steps = raw_col_steps
            step = None
            thickness = _resolve_thickness(pm_items, fallback_spacing_mm=None)
        return _SourceStack(
            datasets=datasets,
            study_uid=study_uid,
            series_uid=selected_uid,
            frame_of_reference_uid=frame_of_reference_uid,
            rows=rows,
            cols=cols,
            num_slices=num_frames,
            positions_lps=sorted_positions,
            row_steps_lps=sorted_row_steps,
            col_steps_lps=sorted_col_steps,
            slice_step_lps=step,
            slice_thickness_mm=thickness,
            frame_order=order,
            series_number=_series_number(first),
        )

    # Classic single-frame DICOM stack (1 or more slices).
    num_slices = len(datasets)
    if num_slices * rows * cols * 2 > outputs.MAX_DECODED_BYTES:
        raise ValueError(
            f"DICOM series grid ({num_slices}x{rows}x{cols}) exceeds decoded memory limit"
        )
    seen_sops: set[str] = set()
    ref_spacing = _float_vector(first, "PixelSpacing", 2)
    ref_iop = _float_vector(first, "ImageOrientationPatient", 6)
    if np.any(ref_spacing <= 0):
        raise ValueError("Source DICOM has non-positive PixelSpacing")
    ref_dir = ref_iop.reshape(2, 3)
    if not np.allclose(ref_dir @ ref_dir.T, np.eye(2), atol=_GRID_ATOL_MM, rtol=0):
        raise ValueError("Source DICOM has non-orthonormal ImageOrientationPatient")

    pos_list = []
    row_step_list = []
    col_step_list = []
    for ds in datasets:
        sop_uid = _uid_tag(ds, "SOPInstanceUID")
        if sop_uid in seen_sops:
            raise ValueError(f"Duplicate SOPInstanceUID in source DICOM series: {sop_uid}")
        seen_sops.add(sop_uid)
        if _uid_tag(ds, "StudyInstanceUID") != study_uid:
            raise ValueError("Source DICOM StudyInstanceUID varies across slices")
        if _uid_tag(ds, "SeriesInstanceUID") != selected_uid:
            raise ValueError("Source DICOM SeriesInstanceUID varies across slices")
        if _uid_tag(ds, "FrameOfReferenceUID") != frame_of_reference_uid:
            raise ValueError("Source DICOM FrameOfReferenceUID varies across slices")
        if _positive_int_tag(ds, "Rows") != rows or _positive_int_tag(ds, "Columns") != cols:
            raise ValueError("Source DICOM Rows or Columns vary across slices")
        spacing = _float_vector(ds, "PixelSpacing", 2)
        iop = _float_vector(ds, "ImageOrientationPatient", 6)
        if (
            not np.allclose(ref_spacing, spacing, atol=_GRID_ATOL_MM, rtol=0)
            or not np.allclose(ref_iop, iop, atol=_GRID_ATOL_MM, rtol=0)
        ):
            raise ValueError("Source DICOM PixelSpacing or ImageOrientationPatient varies")
        pos_list.append(_float_vector(ds, "ImagePositionPatient", 3))
        row_step_list.append(iop[3:6] * float(spacing[0]))
        col_step_list.append(iop[:3] * float(spacing[1]))

    positions = np.stack(pos_list, axis=0)
    row_steps = np.stack(row_step_list, axis=0)
    col_steps = np.stack(col_step_list, axis=0)
    row_cos = ref_iop[:3]
    col_cos = ref_iop[3:6]
    slice_step: NDArray[np.float64] | None = None
    if num_slices >= 2:
        normal = np.cross(row_cos, col_cos)
        normal /= float(np.linalg.norm(normal))
        order = np.argsort(positions @ normal, kind="mergesort")
        datasets = [datasets[int(index)] for index in order]
        positions = positions[order]
        row_steps = row_steps[order]
        col_steps = col_steps[order]
        slice_step, distance = _validate_slice_progression(positions, row_cos, col_cos)
        thickness = _resolve_thickness(datasets, fallback_spacing_mm=distance)
    else:
        thickness = _resolve_thickness(datasets, fallback_spacing_mm=None)

    return _SourceStack(
        datasets=datasets,
        study_uid=study_uid,
        series_uid=selected_uid,
        frame_of_reference_uid=frame_of_reference_uid,
        rows=rows,
        cols=cols,
        num_slices=num_slices,
        positions_lps=positions,
        row_steps_lps=row_steps,
        col_steps_lps=col_steps,
        slice_step_lps=slice_step,
        slice_thickness_mm=thickness,
        frame_order=np.arange(num_slices, dtype=np.intp),
        series_number=_series_number(first),
    )


def _signed_unit_axis(column: NDArray[np.float64]) -> tuple[int, int] | None:
    """Return ``(axis, sign)`` if ``column`` is a signed standard basis vector within tolerance."""
    import numpy as np

    axis = int(np.argmax(np.abs(column)))
    value = float(column[axis])
    if abs(abs(value) - 1.0) > _PERM_ATOL:
        return None
    for idx in range(3):
        if idx != axis and abs(float(column[idx])) > _PERM_ATOL:
            return None
    return axis, (1 if value > 0 else -1)


def _verify_all_slice_corners(
    stack: _SourceStack,
    mask_origin: NDArray[np.float64],
    mask_linear: NDArray[np.float64],
    perm: tuple[int, int, int],
    axis_signs: tuple[int, int, int],
) -> None:
    """Verify all four corners of every source slice using that slice's own DICOM geometry."""
    import numpy as np

    lps_to_ras = np.array([-1.0, -1.0, 1.0], dtype=np.float64)
    positions_ras = stack.positions_lps * lps_to_ras
    row_steps_ras = stack.row_steps_lps * lps_to_ras
    col_steps_ras = stack.col_steps_lps * lps_to_ras
    dicom_shape = (stack.num_slices, stack.rows, stack.cols)
    ks = np.arange(stack.num_slices, dtype=np.float64)
    k_idx = ks if axis_signs[0] > 0 else float(dicom_shape[0] - 1) - ks
    max_r = float(stack.rows - 1)
    max_c = float(stack.cols - 1)

    for r in (0.0, max_r):
        r_idx = r if axis_signs[1] > 0 else max_r - r
        for c in (0.0, max_c):
            c_idx = c if axis_signs[2] > 0 else max_c - c
            p_dicom = positions_ras + r * row_steps_ras + c * col_steps_ras
            ijk = np.empty((stack.num_slices, 3), dtype=np.float64)
            ijk[:, perm[0]] = k_idx
            ijk[:, perm[1]] = r_idx
            ijk[:, perm[2]] = c_idx
            p_mask = mask_origin + ijk @ mask_linear.T
            errors = np.linalg.norm(p_dicom - p_mask, axis=1)
            worst = float(np.max(errors))
            if not math.isfinite(worst) or worst > _CORNER_TOL_MM:
                raise ValueError(
                    f"NIfTI mask corner differs from source DICOM by {worst:.4f} mm; "
                    "export requires matching physical grids"
                )


def _align_mask_to_dicom(
    mask_data: NDArray[np.generic],
    mask_affine_mm: NDArray[np.float64],
    stack: _SourceStack,
) -> NDArray[np.generic]:
    """Align a 3D NIfTI mask to DICOM ``(slice, row, col)`` in source frame order.

    Never resamples: rejects any mismatch in voxel grid, spacing, orientation, or origin,
    and checks all four corners of every source slice against its own DICOM header.
    """
    import numpy as np

    lps_to_ras = np.array([-1.0, -1.0, 1.0], dtype=np.float64)
    origin_ras = stack.positions_lps[0] * lps_to_ras
    row_step_ras = stack.row_steps_lps[0] * lps_to_ras
    col_step_ras = stack.col_steps_lps[0] * lps_to_ras
    mask_linear = mask_affine_mm[:3, :3]
    mask_origin = mask_affine_mm[:3, 3]
    inv_linear = np.linalg.inv(mask_linear)
    origin_idx = inv_linear @ (origin_ras - mask_origin)
    dicom_shape = (stack.num_slices, stack.rows, stack.cols)

    if stack.slice_step_lps is not None:
        slice_step_ras = stack.slice_step_lps * lps_to_ras
        dicom_cols = np.column_stack([slice_step_ras, row_step_ras, col_step_ras])
        transform = inv_linear @ dicom_cols
        axes: list[int] = []
        signs: list[int] = []
        for dim in range(3):
            mapped = _signed_unit_axis(transform[:, dim])
            if mapped is None:
                raise ValueError(
                    "NIfTI mask grid does not match source DICOM spacing or orientation; "
                    "export requires an aligned mask without resampling"
                )
            axes.append(mapped[0])
            signs.append(mapped[1])
        if len(set(axes)) != 3:
            raise ValueError("NIfTI mask axes do not form a bijection with the source DICOM grid")
        perm = (axes[0], axes[1], axes[2])
        axis_signs = (signs[0], signs[1], signs[2])
        for dim in range(3):
            if mask_data.shape[perm[dim]] != dicom_shape[dim]:
                raise ValueError(
                    f"NIfTI mask shape {list(mask_data.shape)} does not match source DICOM grid "
                    f"(slices={stack.num_slices}, rows={stack.rows}, cols={stack.cols})"
                )
            expected_origin = 0.0 if axis_signs[dim] > 0 else float(dicom_shape[dim] - 1)
            if abs(float(origin_idx[perm[dim]]) - expected_origin) > _ORIGIN_IDX_ATOL:
                raise ValueError(
                    "NIfTI mask origin does not align with the source DICOM stack"
                )
    else:
        inplane_cols = np.column_stack([row_step_ras, col_step_ras])
        transform_2d = np.asarray(inv_linear @ inplane_cols, dtype=np.float64)
        mapped_r = _signed_unit_axis(transform_2d[:, 0])
        mapped_c = _signed_unit_axis(transform_2d[:, 1])
        if mapped_r is None or mapped_c is None or mapped_r[0] == mapped_c[0]:
            raise ValueError(
                "NIfTI mask in-plane grid does not match single-slice source DICOM spacing or "
                "orientation"
            )
        ax_r, sign_r = mapped_r
        ax_c, sign_c = mapped_c
        ax_z = ({0, 1, 2} - {ax_r, ax_c}).pop()
        if (
            mask_data.shape[ax_z] != 1
            or mask_data.shape[ax_r] != stack.rows
            or mask_data.shape[ax_c] != stack.cols
        ):
            raise ValueError(
                f"NIfTI mask shape {list(mask_data.shape)} does not match single-slice DICOM "
                f"(rows={stack.rows}, cols={stack.cols})"
            )
        exp_r = 0.0 if sign_r > 0 else float(stack.rows - 1)
        exp_c = 0.0 if sign_c > 0 else float(stack.cols - 1)
        if (
            abs(float(origin_idx[ax_z])) > _ORIGIN_IDX_ATOL
            or abs(float(origin_idx[ax_r]) - exp_r) > _ORIGIN_IDX_ATOL
            or abs(float(origin_idx[ax_c]) - exp_c) > _ORIGIN_IDX_ATOL
        ):
            raise ValueError("NIfTI mask origin does not align with the single-slice source DICOM")
        perm = (ax_z, ax_r, ax_c)
        axis_signs = (1, sign_r, sign_c)

    _verify_all_slice_corners(stack, mask_origin, mask_linear, perm, axis_signs)

    aligned = np.transpose(mask_data, perm)
    flip_axes = tuple(axis for axis, sign in enumerate(axis_signs) if sign < 0)
    if flip_axes:
        aligned = np.flip(aligned, axis=flip_axes)

    # Map spatially sorted slices back to the source DICOM's original frame order.
    if not np.array_equal(stack.frame_order, np.arange(stack.num_slices, dtype=np.intp)):
        inverse_order = np.argsort(stack.frame_order)
        aligned = aligned[inverse_order]
    return aligned


def _dicom_voxel_ml(stack: _SourceStack) -> float:
    """Return physical voxel volume in mL from the verified source DICOM geometry."""
    import numpy as np

    if stack.slice_step_lps is not None:
        matrix = np.column_stack([
            stack.slice_step_lps, stack.row_steps_lps[0], stack.col_steps_lps[0],
        ])
        voxel_mm3 = abs(float(np.linalg.det(matrix)))
    else:
        row_mm = float(np.linalg.norm(stack.row_steps_lps[0]))
        col_mm = float(np.linalg.norm(stack.col_steps_lps[0]))
        voxel_mm3 = row_mm * col_mm * stack.slice_thickness_mm
    voxel_ml = voxel_mm3 / 1000.0
    if not math.isfinite(voxel_ml) or voxel_ml <= 0:
        raise ValueError("Invalid source DICOM voxel volume")
    return voxel_ml


def _remap_contiguous(
    aligned: NDArray[np.generic],
    foreground: Sequence[tuple[int, int]],
) -> NDArray[np.uint8] | NDArray[np.uint16]:
    """Remap present non-zero source labels to contiguous ``1..K`` in C-contiguous layout."""
    import numpy as np

    out_dtype: type[np.uint8] | type[np.uint16] = (
        np.uint8 if len(foreground) <= 255 else np.uint16
    )
    already_contiguous = all(
        source_label == seg_num for seg_num, (source_label, _) in enumerate(foreground, start=1)
    )
    if already_contiguous and aligned.dtype == out_dtype:
        return cast(
            "NDArray[np.uint8] | NDArray[np.uint16]",
            np.ascontiguousarray(aligned, dtype=out_dtype),
        )
    max_label = foreground[-1][0]
    if aligned.dtype.kind in "ui" and max_label <= 65_535:
        lut = np.zeros(max_label + 1, dtype=out_dtype)
        for seg_num, (source_label, _) in enumerate(foreground, start=1):
            lut[source_label] = seg_num
        indices = cast("NDArray[np.integer]", aligned)
        return cast(
            "NDArray[np.uint8] | NDArray[np.uint16]",
            np.ascontiguousarray(lut[indices]),
        )
    remapped = np.zeros(aligned.shape, dtype=out_dtype)
    for seg_num, (source_label, _) in enumerate(foreground, start=1):
        remapped[aligned == source_label] = seg_num
    return cast("NDArray[np.uint8] | NDArray[np.uint16]", remapped)


def _check_packed_seg_budget(
    pixel_array: NDArray[np.uint8] | NDArray[np.uint16], num_segments: int,
) -> int:
    """Count non-empty ``(segment, slice)`` frames and reject oversized SEG payloads upfront."""
    import numpy as np

    num_slices, rows, cols = pixel_array.shape
    frame_bytes = (rows * cols + 7) // 8
    total_frames = 0
    for z in range(num_slices):
        plane = pixel_array[z]
        if num_segments <= 255 and pixel_array.dtype == np.uint8:
            counts = np.bincount(plane.ravel(), minlength=num_segments + 1)
            total_frames += int(np.count_nonzero(counts[1:]))
        else:
            present = np.unique(plane)
            total_frames += int(np.count_nonzero(present))
    min_bytes = total_frames * frame_bytes
    if min_bytes > outputs.MAX_OUTPUT_BYTES:
        raise ValueError(
            f"Exported DICOM SEG would require at least {min_bytes} bytes of bit-packed pixel "
            f"data across {total_frames} frames; outputs are limited to "
            f"{outputs.MAX_OUTPUT_BYTES} bytes"
        )
    return total_frames


def _clone_dataset_elements(ds: Dataset) -> Dataset:
    """Create a shallow copy with independent element wrappers while keeping PixelData shared.

    Private elements are skipped because ``highdicom`` never reads them and decoding
    malformed vendor data can fail. Values keep pydicom's lenient read conversion;
    validating them again would reject invalid numeric strings in unrelated elements.
    """
    from pydicom.dataelem import DataElement
    from pydicom.dataset import Dataset, FileDataset

    if isinstance(ds, FileDataset):
        cloned: Dataset = FileDataset(
            "", {}, preamble=ds.preamble, file_meta=ds.file_meta,
        )
    else:
        cloned = Dataset()
    for tag in list(ds.keys()):
        if tag.is_private:
            continue
        if tag == 0x7FE00010:
            cloned.add(ds.get_item(tag))
        else:
            elem = ds[tag]
            value = list(elem.value) if elem.VR == "SQ" else elem.value
            cloned.add(DataElement(elem.tag, elem.VR, value, already_converted=True))
    return cloned


def _canonicalize_source_datasets(stack: _SourceStack) -> list[FileDataset]:
    """Return shallow-copied datasets with shared/consistent spatial metadata for highdicom."""
    import numpy as np
    from pydicom.dataset import Dataset
    from pydicom.valuerep import format_number_as_ds

    spacing_between = (
        float(np.linalg.norm(stack.slice_step_lps))
        if stack.slice_step_lps is not None
        else stack.slice_thickness_mm
    )
    spacing_ds = format_number_as_ds(spacing_between)
    thickness_ds = format_number_as_ds(stack.slice_thickness_mm)
    first = stack.datasets[0]
    is_enhanced = len(stack.datasets) == 1 and (
        _positive_int_tag(first, "NumberOfFrames", default=1) > 1
        or "PerFrameFunctionalGroupsSequence" in first
        or "SharedFunctionalGroupsSequence" in first
    )
    if is_enhanced:
        src = cast("FileDataset", _clone_dataset_elements(first))
        per_frame = list(cast("Sequence[Dataset]", src.get("PerFrameFunctionalGroupsSequence", ())))
        shared = _sequence_first(src, "SharedFunctionalGroupsSequence")
        shared_item = _clone_dataset_elements(shared) if shared is not None else Dataset()

        po = _sequence_first(shared_item, "PlaneOrientationSequence")
        if po is None and per_frame:
            po = _sequence_first(per_frame[0], "PlaneOrientationSequence")
        if po is not None:
            shared_item.PlaneOrientationSequence = [_clone_dataset_elements(po)]

        pm = _sequence_first(shared_item, "PixelMeasuresSequence")
        if pm is None and per_frame:
            pm = _sequence_first(per_frame[0], "PixelMeasuresSequence")
        pm_item = _clone_dataset_elements(pm) if pm is not None else Dataset()
        if _positive_float_tag(pm_item, "SliceThickness") is None:
            pm_item.SliceThickness = thickness_ds
        if (
            stack.slice_step_lps is not None
            or _positive_float_tag(pm_item, "SpacingBetweenSlices") is None
        ):
            pm_item.SpacingBetweenSlices = spacing_ds
        shared_item.PixelMeasuresSequence = [pm_item]
        src.SharedFunctionalGroupsSequence = [shared_item]

        if per_frame:
            cleaned_frames: list[Dataset] = []
            for group in per_frame:
                frame_copy = _clone_dataset_elements(group)
                if "PlaneOrientationSequence" in frame_copy:
                    del frame_copy.PlaneOrientationSequence
                if "PixelMeasuresSequence" in frame_copy:
                    del frame_copy.PixelMeasuresSequence
                cleaned_frames.append(frame_copy)
            src.PerFrameFunctionalGroupsSequence = cleaned_frames
        return [src]

    ref_iop = first.ImageOrientationPatient
    ref_ps = first.PixelSpacing
    canonical: list[FileDataset] = []
    for ds in stack.datasets:
        ds_copy = cast("FileDataset", _clone_dataset_elements(ds))
        ds_copy.ImageOrientationPatient = ref_iop
        ds_copy.PixelSpacing = ref_ps
        if _positive_float_tag(ds_copy, "SliceThickness") is None:
            ds_copy.SliceThickness = thickness_ds
        if (
            stack.slice_step_lps is not None
            or _positive_float_tag(ds_copy, "SpacingBetweenSlices") is None
        ):
            ds_copy.SpacingBetweenSlices = spacing_ds
        canonical.append(ds_copy)
    return canonical


def export_dicom_seg(
    mask_path: str | Path,
    dicom_dir: str | Path,
    output_path: str | Path,
    *,
    series_uid: str | None = None,
    labels: Mapping[int, str] | None = None,
    names_from: OutputNamesFrom = None,
    artifact_kind: str | None = None,
    series_description: str | None = None,
    algorithm_name: str | None = None,
    algorithm_type: SegmentAlgorithmType | None = None,
    root: str | Path | None = None,
) -> ExportedDicomSeg:
    """Write a 3D NIfTI label mask as a bit-packed ``BINARY`` DICOM SEG file.

    Source DICOM headers are inspected without decoding pixel data. The NIfTI
    mask is checked for exact voxel-to-world correspondence across every slice's
    four physical corners (permuting, flipping, or reordering enhanced frames
    losslessly without resampling). Only present non-zero labels are exported,
    remapped to contiguous 1-based ``SegmentNumber`` values with SNOMED CT
    coding and display colors matching ``preview_output``.

    Standalone exports without ``algorithm_name`` default to ``MANUAL``
    provenance (no AI algorithm identification); exports linked to a model or
    run default to ``AUTOMATIC``. The completed file is published atomically
    without replacing any existing entry or following a final symlink.

    Raises:
        FileNotFoundError: ``mask_path`` does not exist.
        NotADirectoryError: ``dicom_dir`` is not a folder.
        FileExistsError: ``output_path`` already exists (including a dangling symlink).
        ValueError: Invalid mask, empty mask, mismatched geometry, multi-phase
            enhanced DICOM, missing DICOM frame of reference, non-``.dcm``
            output path, invalid ``algorithm_type``, or oversized payload.
        ImportError: ``highdicom``, ``pydicom``, ``SimpleITK``, or ``nibabel`` is missing.
    """
    mask_file = outputs.resolve_path(mask_path, root)
    folder = outputs.resolve_path(dicom_dir, root)
    target = resolve_output_path(output_path, root)
    if not mask_file.is_file():
        raise FileNotFoundError(mask_file)
    if not folder.is_dir():
        raise NotADirectoryError(folder)
    if not mask_file.name.lower().endswith((".nii", ".nii.gz")):
        raise ValueError("DICOM SEG export requires a 3D NIfTI mask (.nii or .nii.gz)")
    if not target.name.lower().endswith(".dcm"):
        raise ValueError("output_path must end in .dcm")
    if artifact_kind is not None and artifact_kind not in outputs.MASK_KINDS:
        raise ValueError(f"DICOM SEG export requires a mask artifact; got {artifact_kind!r}")
    resolved_algo_type = _validate_algorithm_type(
        algorithm_type, has_algorithm=bool(algorithm_name and algorithm_name.strip()),
    )

    try:
        import highdicom as hd
        from highdicom.color import CIELabColor
        from highdicom.seg import (
            SegmentAlgorithmTypeValues,
            Segmentation,
            SegmentationTypeValues,
            SegmentDescription,
            SegmentedPropertyType,
        )
        from highdicom.sr import CodedConcept
    except ImportError as error:
        raise ImportError("highdicom is required; install medmlx[dicom]") from error
    try:
        import numpy as np
        from nibabel.spatialimages import HeaderDataError
        from pydicom.uid import generate_uid
    except ImportError as error:
        raise ImportError("pydicom and nibabel are required; install medmlx[dicom]") from error

    from medmlx.grids import header_grid

    stack = _load_source_stack(folder, series_uid)
    try:
        mask_image = outputs.open_nifti(mask_file)
        grid = header_grid(mask_image.header)
        mask_data = np.asanyarray(mask_image.dataobj)
    except (HeaderDataError, EOFError, KeyError) as error:
        raise ValueError(f"Unreadable NIfTI mask: {error}") from error

    mask_affine_mm = np.asarray(grid["affine_mm"], dtype=np.float64)
    counts = outputs.label_counts(mask_data)
    if counts is None or any(value < 0 for value, _ in counts):
        raise ValueError(
            f"Mask requires at most {outputs.MAX_LABELS} nonnegative integral values"
        )
    foreground = [(value, count) for value, count in counts if value != 0]
    if not foreground:
        raise EmptyMaskError("Mask contains no foreground voxels to export as DICOM SEG")

    aligned = _align_mask_to_dicom(mask_data, mask_affine_mm, stack)
    pixel_array = _remap_contiguous(aligned, foreground)
    _check_packed_seg_budget(pixel_array, len(foreground))
    voxel_ml = _dicom_voxel_ml(stack)

    pkg_version = _sanitize_lo(_package_version(), "0.0.0")
    algo_text = _sanitize_lo(algorithm_name, "medmlx")
    default_desc = f"MedMLX {algo_text}" if algorithm_name else "MedMLX Segmentation"
    resolved_description = _sanitize_lo(series_description, _sanitize_lo(default_desc, "MedMLX"))

    algo_type_enum = {
        "AUTOMATIC": SegmentAlgorithmTypeValues.AUTOMATIC,
        "SEMIAUTOMATIC": SegmentAlgorithmTypeValues.SEMIAUTOMATIC,
        "MANUAL": SegmentAlgorithmTypeValues.MANUAL,
    }[resolved_algo_type]
    algorithm_id = (
        None
        if resolved_algo_type == "MANUAL"
        else hd.AlgorithmIdentificationSequence(
            name=algo_text,
            family=CodedConcept(*_DCM_ARTIFICIAL_INTELLIGENCE),
            version=pkg_version,
        )
    )

    label_names = labels or {}
    segment_descriptions: list[SegmentDescription] = []
    exported_segments: list[ExportedSegment] = []
    for seg_num, (source_label, voxel_count) in enumerate(foreground, start=1):
        raw_name = label_names.get(source_label)
        segment_name = _sanitize_lo(raw_name, f"Label {source_label}")
        (cat_code, cat_meaning), (type_code, type_meaning), laterality = _classify_label(raw_name)
        type_concept = CodedConcept(type_code, "SCT", type_meaning)
        prop_type: CodedConcept | SegmentedPropertyType = (
            SegmentedPropertyType(
                type_concept, modifiers=[CodedConcept(laterality[0], "SCT", laterality[1])],
            )
            if laterality is not None
            else type_concept
        )
        r, g, b = outputs.PALETTE[source_label % len(outputs.PALETTE)]
        segment_descriptions.append(
            SegmentDescription(
                segment_number=seg_num,
                segment_label=segment_name,
                segmented_property_category=CodedConcept(cat_code, "SCT", cat_meaning),
                segmented_property_type=prop_type,
                algorithm_type=algo_type_enum,
                algorithm_identification=algorithm_id,
                display_color=CIELabColor.from_rgb(r, g, b),
            )
        )
        exported_segments.append({
            "segment_number": seg_num,
            "source_label": source_label,
            "name": segment_name,
            "voxels": voxel_count,
            "volume_ml": round(voxel_count * voxel_ml, 3),
            "category_code": cat_code,
            "category_meaning": cat_meaning,
            "type_code": type_code,
            "type_meaning": type_meaning,
            "laterality": None if laterality is None else laterality[1],
        })

    seg_series_uid = str(generate_uid())
    seg_sop_uid = str(generate_uid())
    source_datasets = _canonicalize_source_datasets(stack)
    segmentation = Segmentation(
        source_images=source_datasets,
        pixel_array=pixel_array,
        segmentation_type=SegmentationTypeValues.BINARY,
        segment_descriptions=segment_descriptions,
        series_instance_uid=seg_series_uid,
        series_number=stack.series_number,
        sop_instance_uid=seg_sop_uid,
        instance_number=1,
        manufacturer="MedMLX",
        manufacturer_model_name=algo_text,
        software_versions=pkg_version,
        device_serial_number="0",
        content_label=_CONTENT_LABEL,
        content_description=resolved_description,
        omit_empty_frames=True,
    )
    segmentation.SeriesDescription = resolved_description

    anchor = target.parent
    while not anchor.exists():
        anchor = anchor.parent
    with TemporaryDirectory(prefix=".medmlx-seg-", dir=anchor) as staging:
        temporary = Path(staging) / target.name
        segmentation.save_as(temporary, enforce_file_format=True)
        size = temporary.stat().st_size
        if size > outputs.MAX_OUTPUT_BYTES:
            raise ValueError(
                f"Exported DICOM SEG is {size} bytes; outputs are limited to "
                f"{outputs.MAX_OUTPUT_BYTES} bytes"
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        publish_new(temporary, target)

    return {
        "output_path": target.as_posix(),
        "source_series_uid": stack.series_uid,
        "study_uid": stack.study_uid,
        "seg_series_uid": seg_series_uid,
        "seg_sop_instance_uid": seg_sop_uid,
        "frame_of_reference_uid": stack.frame_of_reference_uid,
        "series_description": resolved_description,
        "modality": "SEG",
        "segmentation_type": "BINARY",
        "algorithm_type": resolved_algo_type,
        "shape_zyx": [stack.num_slices, stack.rows, stack.cols],
        "referenced_instances": len(stack.datasets),
        "source_frames": stack.num_slices,
        "seg_frames": int(segmentation.NumberOfFrames),
        "segments": exported_segments,
        "names_from": names_from,
    }

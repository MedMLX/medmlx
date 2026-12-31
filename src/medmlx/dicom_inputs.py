"""Extract conservative discovery inputs from classic DICOM instance headers."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import numpy as np
from medmlx_core.declarations import ImageInput

from medmlx.grids import SliceStack
from medmlx.outputs import refuse_inverted, single_slice_mm
from medmlx.payloads import DicomHeader, DicomSeries, ImageGrid
from medmlx.pet import FDG_CODES, is_fdg_name, require_suv_pixels, stored_units, suv_scale

if TYPE_CHECKING:
    from pydicom.dataset import Dataset

_TAGS = [
    "StudyInstanceUID", "SeriesInstanceUID", "PatientID", "Modality", "SOPClassUID", "ImageType",
    "SeriesDescription", "NumberOfFrames", "AcquisitionContrast", "ContrastBolusAgent",
    "ContrastBolusAgentPhase", "ContrastBolusUsageSequence", "RescaleType",
    "MultienergyCTAcquisition", "Units", "SUVType", "RadiopharmaceuticalInformationSequence",
    "Rows", "Columns", "PixelSpacing", "ImagePositionPatient", "ImageOrientationPatient",
    "FrameOfReferenceUID", "PhotometricInterpretation",
]
_GRID_TAGS = [
    "NumberOfFrames", "Rows", "Columns", "PixelSpacing", "ImagePositionPatient",
    "ImageOrientationPatient", "FrameOfReferenceUID", "SpacingBetweenSlices", "SliceThickness",
]
_PHASES = {
    "arterial": r"\barterial\b",
    "portal_venous": r"\bportal venous\b",
    "venous": r"(?<!portal )\bvenous\b",
    "excretory": r"\bexcretory\b",
    "delayed": r"\bdelayed\b",
}
_SEQUENCES = {
    "t1": r"\bt1(?:w|wi|weighted|ce|c|post|pre|gd)?\b",
    "t2": r"\bt2(?:w|wi|weighted)?\b",
    "flair": r"\b(?:t2)?flair\b",
    "diffusion": r"\b(?:diffusion|dwi)\b",
    "adc": r"\b(?:adc|apparent diffusion coefficient)\b",
}
_NON_CONTRAST_TIMING = (
    r"(?:op|operative|surgical|surgery|ablation|biopsy|procedure|procedural|treatment|"
    r"therapy|chemo|radiation|resection|transplant|embolization|tace|tare|rfa|mwa|cryo|"
    r"drainage|stent|intervention|interventional)"
)
_EXCLUDED_IMAGE_TYPES = frozenset({
    "LOCALIZER", "SECONDARY", "SCOUT", "TOPOGRAM", "SURVEY", "MIP", "MPR", "SUBTRACTION",
    "REFORMATTED", "PROJECTION IMAGE", "SCREEN SAVE",
})


class _UnclearDescription(ValueError):
    """An optional sequence or contrast fact cannot be inferred from the series name."""


def _text(header: Dataset, key: str) -> str:
    return str(header.get(key, "") or "").strip().upper()


def _items(header: Dataset, key: str) -> Sequence[Dataset]:
    return cast("Sequence[Dataset]", header.get(key, ()))


def _contrast(header: Dataset, text: str, image: ImageInput) -> None:
    phases = {name for name, pattern in _PHASES.items() if re.search(pattern, text)}
    if len(phases) > 1:
        raise _UnclearDescription("Multiple contrast phases")
    pre = bool(re.search(
        rf"\b(?:non ?contrast|unenhanced|(?:without|no|wo) (?:iv )?contrast|"
        rf"precontrast|pre(?! {_NON_CONTRAST_TIMING}\b)|ncct|t1pre)\b",
        text,
    ))
    post = bool(re.search(
        rf"\b(?:postcontrast|post(?! {_NON_CONTRAST_TIMING}\b)|enhanced|with (?:iv )?contrast|"
        rf"cect|t1(?:ce|c|gd|post)|t1 (?:ce|gd|c))\b",
        text,
    ))
    for item in (header, *_items(header, "ContrastBolusUsageSequence")):
        phase = _text(item, "ContrastBolusAgentPhase").lower()
        if phase == "pre_contrast":
            pre = True
        elif phase == "post_contrast":
            post = True
        elif phase in _PHASES:
            phases.add(phase)
        elif phase:
            raise ValueError("Unrecognized contrast phase")
    if len(phases) > 1:
        raise ValueError("Multiple contrast phases")
    if phases:
        image["phase"] = phases.pop()
    if "phase" in image or post:
        if pre:
            raise ValueError("Conflicting pre- and postcontrast information")
        image["contrast"] = "enhanced"
    elif pre:
        image["contrast"] = "noncontrast"


def _image_types(header: Dataset) -> tuple[str, ...]:
    raw = header.get("ImageType", ())
    if isinstance(raw, str):
        return tuple(part.strip().upper() for part in raw.split("\\") if part.strip())
    return tuple(
        text for part in cast(Sequence[object], raw) if (text := str(part).strip().upper())
    )


def _mr(header: Dataset, text: str, types: tuple[str, ...], image: ImageInput) -> None:
    sequences = {key for key, pattern in _SEQUENCES.items() if re.search(pattern, text)}
    if "ADC" in types[2:]:
        sequences.add("adc")
    acquisition = _text(header, "AcquisitionContrast")
    if acquisition:
        values = {"T1": "t1", "T2": "t2", "FLUID_ATTENUATED": "flair", "DIFFUSION": "diffusion"}
        if acquisition not in values:
            raise ValueError("Unsupported MR acquisition contrast")
        sequences.add(values[acquisition])
    if sequences == {"t2", "flair"}:
        sequences = {"flair"}
    elif sequences == {"diffusion", "adc"}:
        sequences = {"adc"}
    if len(sequences) > 1:
        if acquisition or "ADC" in types[2:]:
            raise ValueError("Multiple MRI sequences")
        raise _UnclearDescription("Multiple MRI sequences")
    if sequences:
        sequence = sequences.pop()
        if sequence == "t1" and image.get("contrast") == "enhanced":
            sequence = "t1ce"
        elif sequence == "t1" and "contrast" not in image and _text(header, "ContrastBolusAgent"):
            raise ValueError("T1 contrast timing is unclear")
        image["sequence"] = sequence


def _pet(header: Dataset, image: ImageInput) -> None:
    if (units := stored_units(header)) in {"SUV", "BQML", "CNTS"}:
        image["units"] = units
    agents = _items(header, "RadiopharmaceuticalInformationSequence")
    if not agents:
        return
    if len(agents) != 1:
        raise ValueError("Multiple PET tracers")
    agent = agents[0]
    codes = _items(agent, "RadiopharmaceuticalCodeSequence")
    name = _text(agent, "Radiopharmaceutical")
    fdg = is_fdg_name(name)
    if codes:
        if len(codes) != 1:
            raise ValueError("Multiple PET tracer codes")
        code = (_text(codes[0], "CodingSchemeDesignator"), _text(codes[0], "CodeValue"))
        coded_fdg = code in FDG_CODES
        if name and coded_fdg != fdg:
            raise ValueError("Inconsistent PET tracer name and code")
        fdg = coded_fdg
    if fdg:
        image["tracer"] = "FDG"


def _image(header: Dataset, review: list[str] | None) -> ImageInput:
    from pydicom.uid import CTImageStorage, MRImageStorage, PositronEmissionTomographyImageStorage

    modality = _text(header, "Modality")
    classes = {
        "CT": CTImageStorage, "MR": MRImageStorage, "PT": PositronEmissionTomographyImageStorage,
    }
    if (modality not in classes or _text(header, "SOPClassUID") != classes[modality]
            or _text(header, "NumberOfFrames") not in {"", "1"}):
        raise ValueError("Automatic matching supports classic single-frame CT, MR and PT images")
    refuse_inverted(header)
    types = _image_types(header)
    raw = _text(header, "SeriesDescription").lower()
    cleaned_raw = re.sub(r"(?<![a-z0-9])c[\s_-]+spine(?![a-z0-9])", "cervical spine", raw)
    cleaned_text = re.sub(r"\bw\s*/\s*o\b", " without ", cleaned_raw)
    cleaned_text = re.sub(r"\bw\s*/(?=\s|[a-z0-9]|$)", " with ", cleaned_text)
    text = re.sub(r"[^a-z0-9]+", " ", cleaned_text).strip()
    text = re.sub(r"\bnon enhanced\b", "unenhanced", text)
    # Siemens uses t1_mpr for original MPRAGE acquisitions. An explicit MPR type still wins.
    if modality == "MR" and types[:2] == ("ORIGINAL", "PRIMARY"):
        text = re.sub(r"\bt1 mpr\b", "t1", text)
    excluded = r"\b(?:locali[sz]er|scout|topogram|survey|mip|mpr|subtraction)\b"
    if any(token in _EXCLUDED_IMAGE_TYPES for token in types) or re.search(excluded, text):
        raise ValueError("Localizer or derived image")
    if "DERIVED" in types:
        is_primary = len(types) >= 2 and types[1] == "PRIMARY"
        is_axial = len(types) >= 3 and types[2] == "AXIAL"
        is_mr_adc = modality == "MR" and (
            "ADC" in types[2:] or bool(re.search(_SEQUENCES["adc"], text))
        )
        if not (modality in {"CT", "MR"} and is_primary and (is_axial or is_mr_adc)):
            raise ValueError("Localizer or derived image")
    image: ImageInput = {"modality": {"CT": "CT", "MR": "MRI", "PT": "PET"}[modality]}
    if modality == "PT":
        _pet(header, image)
        return image
    # Match normalized text so every separator ("W & W/O", "w+wo") is caught before
    # _contrast reads the trailing "without contrast" as a noncontrast acquisition.
    mixed = (
        r"\b(?:with|w) (?:iv )?(?:and )?(?:without|wo)\b|"
        r"\b(?:without|wo) (?:iv )?(?:and )?(?:with|w)\b|\bww ?o\b|\bmulti ?phase\b"
    )
    try:
        if re.search(mixed, text):
            raise _UnclearDescription("Mixed contrast description")
        if re.search(r"\bt1\s*-\s*c\b|(?:^|[\s,(/])-\s*c\b|\b(?:t1\s*)?c\s*-(?:\s|$)", cleaned_raw):
            raise _UnclearDescription("Ambiguous contrast description")
        _contrast(header, text, image)
        if modality == "MR":
            if re.search(r"\bt2\s*\*|\bt2star\b", raw):
                raise _UnclearDescription("T2* requires separate review")
            _mr(header, text, types, image)
    except _UnclearDescription as error:
        # Explicit selections can still satisfy requirements independent of the missing fact.
        if review is None:
            raise
        if str(error) not in review:
            review.append(str(error))
    if modality == "CT":
        units = _text(header, "RescaleType")
        # PS3.3 C.8.2 specifies HU for original non-localizer, single-energy CT.
        if _text(header, "MultienergyCTAcquisition") not in {"", "NO"}:
            raise ValueError("Check multi-energy CT reconstruction and units")
        if units == "HU" or (not units and len(types) >= 3 and types[0] == "ORIGINAL"
                             and types[2] == "AXIAL"):
            image["units"] = "HU"
    return image


def require_same_patient(patient_ids: set[str]) -> None:
    """A shared study or frame cannot overrule contradictory subject identifiers."""
    if len(patient_ids) > 1:
        raise ValueError("Conflicting DICOM PatientID across channels")


def inspect_series(
    info: DicomHeader, files: tuple[str, ...], ordinal: int, *, patient_ids: set[str] | None = None,
    selected: bool = False,
) -> DicomSeries:
    """Compare acquisition facts across instances without returning patient tags."""
    from pydicom.errors import InvalidDicomError
    from pydicom.filereader import dcmread

    row: DicomSeries = {
        **info, "study_uid": None, "image_input": None, "review": [], "suggested_path": None,
    }
    patient = ""
    first: ImageInput | None = None
    stack = SliceStack()
    for path in files:
        try:
            header = dcmread(path, specific_tags=_TAGS, stop_before_pixels=True)
        except InvalidDicomError:
            row["review"].append("Cannot verify DICOM file metadata")
            return row
        # Compare nonempty IDs in memory only. Never include them in discovery rows or errors.
        current = str(header.get("PatientID") or "").strip()
        if current:
            if patient and current != patient:
                row["review"].append("Conflicting DICOM PatientID across slices")
                return row
            patient = current
        study = _text(header, "StudyInstanceUID")
        if (not study or _text(header, "SeriesInstanceUID") != info["series_uid"]
                or _text(header, "Modality") != info["modality"]
                or row["study_uid"] not in {None, study}):
            row["study_uid"] = None
            row["review"].append("Missing or inconsistent study, series or modality")
            return row
        row["study_uid"] = study
        try:
            image = _image(header, row["review"] if selected else None)
        except ValueError as error:
            row["review"].append(str(error))
            return row
        if first is not None and first != image:
            row["review"].append("Acquisition metadata differs across instances")
            return row
        first = image
        if "grid_error" not in row:
            try:
                stack.add(header)
            except (TypeError, ValueError) as error:
                row["grid_error"] = str(error)
    if first is None:
        raise ValueError("DICOM series contains no files")
    if patient and patient_ids is not None:
        patient_ids.add(patient)
    row["image_input"] = first
    if "grid_error" not in row:
        try:
            row["grid"] = stack.grid()
        except ValueError as error:
            row["grid_error"] = str(error)
    row["suggested_path"] = f"series-{ordinal:03}.nii.gz"
    if first["modality"] == "CT":
        if "units" not in first:
            row["review"].append("CT units unconfirmed")
        if "phase" not in first and first.get("contrast") != "noncontrast":
            row["review"].append("CT phase unspecified")
    if first["modality"] == "MRI" and "sequence" not in first:
        row["review"].append("MRI sequence unspecified")
    if first["modality"] == "PET":
        if first.get("units") == "BQML":
            # convert_dicom scales these images, so their input is SUV once converted.
            try:
                suv_scale(files)
            except ValueError as error:
                row["review"].append(f"Cannot convert Bq/mL to SUV: {error}")
            else:
                first["units"], row["stored_units"] = "SUV", "BQML"
        elif first.get("units") == "SUV":
            try:
                require_suv_pixels(files)
            except ValueError as error:
                del first["units"]
                row["review"].append(f"Labeled SUV, but {error}")
        if "tracer" not in first:
            row["review"].append("PET tracer unconfirmed")
        if first.get("units") != "SUV":
            row["review"].append("PET values are not confirmed as SUV")
    return row


def series_grid(files: Sequence[str]) -> ImageGrid | None:
    """Return the LPS grid that ``convert_dicom`` writes for classic single-frame instances.

    Reads only plane geometry, so series that discovery leaves for review are
    checked too. One instance gives a one-slice grid whose third axis is the
    plane normal scaled by SpacingBetweenSlices, then SliceThickness, then
    1 mm if both are absent. Returns None for multi-frame instances and for one
    instance without usable plane geometry; conversion reads those from other
    tags or defaults, so this pass cannot predict their grid.

    Raises:
        ValueError: A header is unreadable, or several instances do not form one
            uniform stack, which conversion also rejects.
    """
    from pydicom.errors import InvalidDicomError
    from pydicom.filereader import dcmread

    stack = SliceStack()
    header: Dataset | None = None
    for path in files:
        try:
            header = dcmread(path, specific_tags=_GRID_TAGS, stop_before_pixels=True)
        except InvalidDicomError as error:
            raise ValueError(f"Cannot read DICOM header: {path}") from error
        if _text(header, "NumberOfFrames") not in {"", "1"}:
            return None
        try:
            stack.add(header)
        except (TypeError, ValueError) as error:
            if len(files) == 1:
                return None
            raise ValueError(str(error)) from error
    if len(files) != 1 or header is None:
        return stack.grid()
    try:
        spacing = single_slice_mm(header) or 1.0
    except ValueError:
        return None
    normal = np.cross(stack.axes[:3, 0], stack.axes[:3, 1])
    stack.axes[:3, 2] = normal / np.linalg.norm(normal) * spacing
    grid: ImageGrid = {"shape": [*stack.plane, 1], "affine_mm": stack.axes.tolist()}
    if stack.frame:
        grid["frame_uid"] = stack.frame
    return grid

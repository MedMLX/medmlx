"""Scale PET activity concentration to body-weight SUV from DICOM headers.

The scale follows the vendor-neutral SUVbw procedure of the RSNA Quantitative Imaging
Biomarkers Alliance. SUVbw in g/mL is the activity concentration in Bq/mL times the
body weight in g, divided by the injected dose in Bq decayed to the reference time of the
images.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, time
from typing import TYPE_CHECKING, Literal, cast

if TYPE_CHECKING:
    import nibabel
    from pydicom.dataset import Dataset

type PetUnits = Literal["suv", "source"]

_SERIES_TAGS = [
    "Units", "SUVType", "CorrectedImage", "DecayCorrection", "PatientWeight", "SeriesDate",
    "SeriesTime", "TimezoneOffsetFromUTC", "RadiopharmaceuticalInformationSequence",
]
_TAGS = [
    *_SERIES_TAGS, "AcquisitionDate", "AcquisitionTime", "ActualFrameDuration", "DecayFactor",
    "RescaleSlope", "PixelPaddingValue",
]
# Voxels above this cannot be SUV. Activity concentrations in Bq/mL reach tens of thousands.
_MAX_PLAUSIBLE_SUV = 1000.0
# A clinical or small-animal dose is at least 1 MBq. Lower values were stored in MBq or mCi.
_MIN_DOSE_BQ = 1e6
_MAX_DOSE_BQ = 1e10
# Above the heaviest person on record. A higher value was stored in grams.
_MAX_WEIGHT_KG = 700.0
_MAX_HALF_LIVES = 10.0
# Oxygen-15, rubidium-82, nitrogen-13, carbon-11, copper-62, gallium-68, fluorine-18,
# copper-61, scandium-44, copper-64, yttrium-86, bromine-76, terbium-152, yttrium-90,
# zirconium-89 and iodine-124.
_HALF_LIVES_S = (
    122.2, 75.5, 597.9, 1221.6, 580.2, 4062.6, 6586.2, 12020.0, 14500.0, 45720.0, 53064.0,
    58320.0, 63000.0, 230600.0, 282280.0, 360800.0,
)
# Scanners round this factor and place the images of one bed position slightly differently.
_DECAY_FACTOR_TOLERANCE = 1.02
_NOTE = "PET units: "


@dataclass(frozen=True, slots=True)
class SuvScale:
    """The factor from Bq/mL to SUVbw and the decay time it accounts for."""

    factor: float
    decay_seconds: float


def stored_units(header: Dataset) -> str:
    """Return the PET pixel units: SUV, another DICOM code such as BQML, or empty text."""
    units = str(header.get("Units", "") or "").strip().upper()
    if units not in ("GML", "SUV"):
        return units
    # Both also hold lean-body-mass and body-surface variants of SUV.
    kind = str(header.get("SUVType", "") or "").strip().upper()
    return "SUV" if kind in {"", "BW"} else f"SUV{kind}"


def _text(header: Dataset, key: str) -> str:
    value = str(header.get(key, "") or "").strip()
    if not value:
        raise ValueError(f"missing {key}")
    return value


def _positive(header: Dataset, key: str) -> float:
    try:
        value = float(_text(header, key))
    except ValueError as error:
        raise ValueError(f"missing or invalid {key}") from error
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"missing or invalid {key}")
    return value


def _clock(value: str, key: str) -> time:
    """Parse a DICOM time. One without minutes is too coarse to compute decay."""
    from pydicom.valuerep import TM

    parsed = TM(value) if re.match(r"\d{4}", value) else None
    if parsed is None:
        raise ValueError(f"{key} has no minutes")
    return parsed


def _moment(header: Dataset, prefix: str) -> datetime:
    from pydicom.valuerep import DA

    date = DA(_text(header, f"{prefix}Date"))
    if date is None:
        raise ValueError(f"missing {prefix}Date")
    return datetime.combine(date, _clock(_text(header, f"{prefix}Time"), f"{prefix}Time"))


def _injection(agent: Dataset, header: Dataset, reference: datetime) -> datetime:
    """Return the injection time on the scanner clock; a time alone is on the scan day."""
    from pydicom.valuerep import DA, DT

    stamp = str(agent.get("RadiopharmaceuticalStartDateTime", "") or "").strip()
    clock = str(agent.get("RadiopharmaceuticalStartTime", "") or "").strip()
    start = _clock(clock, "RadiopharmaceuticalStartTime") if clock else None
    # DICOM allows a date and time to stop after any part, such as the day.
    full = DT(stamp) if re.match(r"\d{12}", stamp) else None
    if full is None:
        if start is None:
            raise ValueError("missing RadiopharmaceuticalStartTime")
        day = DA(stamp[:8]) if re.match(r"\d{8}", stamp) else None
        return datetime.combine(day or reference.date(), start)
    if full.tzinfo is not None:
        zone = str(header.get("TimezoneOffsetFromUTC", "") or "").strip()
        if zone:
            full = full.astimezone(datetime.strptime(zone, "%z").tzinfo)
        elif start is None:
            raise ValueError("missing TimezoneOffsetFromUTC for the time zone of the injection")
        full = full.replace(tzinfo=None)
    if start is not None and full.time().replace(microsecond=0) != start.replace(microsecond=0):
        raise ValueError("RadiopharmaceuticalStartDateTime and StartTime disagree")
    return full


def _half_life(agent: Dataset) -> float:
    """Return the half-life in seconds, which must be that of a known PET nuclide."""
    value = _positive(agent, "RadionuclideHalfLife")
    if not any(math.isclose(value, known, rel_tol=0.03) for known in _HALF_LIVES_S):
        raise ValueError("RadionuclideHalfLife is not that of a known PET nuclide in seconds")
    return value


def _require_scan_start(headers: Sequence[Dataset], begun: float, half_life: float) -> None:
    """Refuse part of a longer scan, whose headers no longer hold the time it started.

    ``DecayFactor`` is the correction applied to one image. ``begun`` is the time in seconds
    from the assumed start of the scan to the first image, which must explain that factor.
    """
    first = min(headers, key=lambda header: _moment(header, "Acquisition"))
    if not first.get("DecayFactor") or not first.get("ActualFrameDuration"):
        return
    during = _positive(first, "ActualFrameDuration") / 1000.0
    explained = 2.0 ** ((begun + during) / half_life)
    if _positive(first, "DecayFactor") > _DECAY_FACTOR_TOLERANCE * explained:
        raise ValueError("DecayFactor shows that the scan started before this series does")


def suv_scale(files: Sequence[str]) -> SuvScale:
    """Return the SUVbw scale of one Bq/mL series from the headers of all its files.

    With decay correction to the start of the scan, the reference time is the series time.
    A series time after the first acquisition was rewritten by later processing, and the first
    acquisition time replaces it. Images corrected to the injection time need no decay.

    Raises:
        ValueError: The images are not Bq/mL with attenuation and decay correction, a needed
            header is missing or implausible, or the headers differ between files. The
            message names headers and never contains their values.
    """
    from pydicom.filereader import dcmread

    headers = [dcmread(name, specific_tags=_TAGS, stop_before_pixels=True) for name in files]
    if not headers:
        raise ValueError("the series contains no files")
    first = headers[0]
    for header in headers:
        if any(header.get(key) != first.get(key) for key in _SERIES_TAGS):
            raise ValueError("PET scaling headers differ between files")
        _positive(header, "RescaleSlope")
        if header.get("PixelPaddingValue"):
            raise ValueError("PixelPaddingValue marks voxels that would become uptake")
    if stored_units(first) != "BQML":
        raise ValueError(f"stored units are {stored_units(first) or 'missing'}, not BQML")
    raw = first.get("CorrectedImage") or ()
    corrections = {raw.upper()} if isinstance(raw, str) else {
        str(item).strip().upper() for item in cast(Sequence[object], raw)
    }
    for code, label in (("ATTN", "attenuation"), ("DECY", "decay")):
        if code not in corrections:
            raise ValueError(f"CorrectedImage does not list {label} correction ({code})")
    agents = cast("Sequence[Dataset]", first.get("RadiopharmaceuticalInformationSequence", ()))
    if len(agents) != 1:
        raise ValueError("RadiopharmaceuticalInformationSequence must describe one tracer")
    dose, weight = _positive(agents[0], "RadionuclideTotalDose"), _positive(first, "PatientWeight")
    if not _MIN_DOSE_BQ <= dose <= _MAX_DOSE_BQ:
        size = "small" if dose < _MIN_DOSE_BQ else "large"
        raise ValueError(f"RadionuclideTotalDose is too {size} to be in Bq")
    if weight > _MAX_WEIGHT_KG:
        raise ValueError("PatientWeight is too large to be in kg")
    correction = _text(first, "DecayCorrection").upper()
    if correction == "ADMIN":
        return SuvScale(weight * 1000.0 / dose, 0.0)
    if correction != "START":
        raise ValueError("DecayCorrection must be START or ADMIN")
    half_life = _half_life(agents[0])
    acquired = min(_moment(header, "Acquisition") for header in headers)
    reference = min(_moment(first, "Series"), acquired)
    _require_scan_start(headers, (acquired - reference).total_seconds(), half_life)
    elapsed = (reference - _injection(agents[0], first, reference)).total_seconds()
    if not 0 <= elapsed <= _MAX_HALF_LIVES * half_life:
        raise ValueError("the injection time does not precede the scan by a plausible interval")
    decayed = dose * 2.0 ** (-elapsed / half_life)
    return SuvScale(weight * 1000.0 / decayed, elapsed)


def nifti_label(units: str) -> str:
    """Return the NIfTI description that records the PET units of a converted series."""
    return f"{_NOTE}{units or 'unknown'}"


def require_suv(image: nibabel.Nifti1Image, *, header_only: bool = False) -> bool:
    """Reject a PET NIfTI that cannot hold SUV.

    NIfTI has no field for PET units. This reads the note ``convert_dicom`` leaves in the
    description. Without a note it reads the largest voxel, which reveals activity
    concentrations but cannot confirm that smaller values are SUV.

    Returns:
        Whether the file was judged. It was not when it carries no note and ``header_only``
        keeps the voxels unread.

    Raises:
        ValueError: The note names other units, the largest voxel is too high for SUV, or
            the voxels exceed the memory budget.
    """
    import numpy as np
    from medmlx_core.budget import check_budget

    note = image.header["descrip"].tobytes().decode("latin-1").strip("\0 ")
    if note == nifti_label("SUV"):
        return True
    if note.startswith(_NOTE):
        raise ValueError(f"values are {note.removeprefix(_NOTE)}, not SUV")
    if header_only:
        return False
    check_budget("PET", math.prod(image.shape) * image.get_data_dtype().itemsize)
    # fmax skips NaN, which some converters write outside the body.
    peak = float(np.fmax.reduce(np.asanyarray(image.dataobj), axis=None, initial=0.0))
    if peak > _MAX_PLAUSIBLE_SUV:
        raise ValueError(
            f"values reach {peak:,.0f}, too high for SUV and typical of Bq/mL. Convert the "
            "DICOM series with convert_dicom, which writes SUV"
        )
    return True


__all__ = ["PetUnits", "SuvScale", "nifti_label", "require_suv", "stored_units", "suv_scale"]

"""Scale PET activity concentration to body-weight SUV from DICOM headers.

The scale follows the vendor-neutral SUVbw procedure of the RSNA Quantitative Imaging
Biomarkers Alliance. SUVbw in g/mL is the activity concentration in Bq/mL times the
body weight in g, divided by the injected dose in Bq decayed to the reference time of the
images.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, time, timedelta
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
    "RescaleSlope", "RescaleIntercept", "PixelPaddingValue", "PixelPaddingRangeLimit",
    # Without it, signed padding in a file with implicit types reads as a positive number.
    "PixelRepresentation",
]
# Voxels above this cannot be SUV. Activity concentrations in Bq/mL reach tens of thousands.
_MAX_PLAUSIBLE_SUV = 1000.0
# A clinical or small-animal dose is at least 1 MBq. Lower values were stored in MBq or mCi.
_MIN_DOSE_BQ = 1e6
_MAX_DOSE_BQ = 1e10
# From a young mouse to above the heaviest person on record. A higher value was in grams.
_MIN_WEIGHT_KG = 0.005
_MAX_WEIGHT_KG = 700.0
_MAX_HALF_LIVES = 10.0
_HALF_LIVES_S = {
    ("rubidium", "rb", 82): 75.5, ("oxygen", "o", 15): 122.2, ("copper", "cu", 62): 580.2,
    ("nitrogen", "n", 13): 597.9, ("carbon", "c", 11): 1221.6, ("gallium", "ga", 68): 4062.6,
    ("fluorine", "f", 18): 6586.2, ("copper", "cu", 61): 12020.0,
    ("scandium", "sc", 44): 14500.0, ("copper", "cu", 64): 45720.0,
    ("yttrium", "y", 86): 53064.0, ("bromine", "br", 76): 58320.0,
    ("terbium", "tb", 152): 63000.0, ("yttrium", "y", 90): 230600.0,
    ("zirconium", "zr", 89): 282280.0, ("iodine", "i", 124): 360800.0,
}
_F18 = r"(?:F18|18F|FLUORINE18|18FLUORINE)"
_FDG = re.compile(rf"{_F18}?(?:FDG|FLUORODEOXYGLUCOSE|FLUDEOXYGLUCOSE){{1,2}}{_F18}?")
FDG_CODES = frozenset({("SCT", "35321007"), ("SRT", "C-B1031")})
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


def _parsed[T](parse: Callable[[str], T], value: str, key: str) -> T:
    """Parse one header value. The parser's own error would repeat the patient's dates."""
    try:
        return parse(value)
    except ValueError:
        raise ValueError(f"invalid {key}") from None


def _clock(value: str, key: str) -> time:
    """Parse a DICOM time. One without minutes is too coarse to compute decay."""
    from pydicom.valuerep import TM

    parsed = _parsed(TM, value, key) if re.match(r"\d{4}", value) else None
    if parsed is None:
        raise ValueError(f"{key} has no minutes")
    return parsed


def _moment(header: Dataset, prefix: str) -> datetime:
    from pydicom.valuerep import DA

    date = _parsed(DA, _text(header, f"{prefix}Date"), f"{prefix}Date")
    if date is None:
        raise ValueError(f"missing {prefix}Date")
    return datetime.combine(date, _clock(_text(header, f"{prefix}Time"), f"{prefix}Time"))


def _injection(
    agent: Dataset, header: Dataset, reference: datetime, half_life: float,
) -> datetime:
    """Return the injection time on the scanner clock.

    A time without a date is on the scan day, unless the tracer lasts long enough that the
    same time on the day before is plausible too.
    """
    from pydicom.valuerep import DA, DT

    stamp = str(agent.get("RadiopharmaceuticalStartDateTime", "") or "").strip()
    clock = str(agent.get("RadiopharmaceuticalStartTime", "") or "").strip()
    start = _clock(clock, "RadiopharmaceuticalStartTime") if clock else None
    # DICOM allows a date and time to stop after any part, such as the day.
    key = "RadiopharmaceuticalStartDateTime"
    full = _parsed(DT, stamp, key) if re.match(r"\d{12}", stamp) else None
    if full is None:
        if start is None:
            raise ValueError("missing RadiopharmaceuticalStartTime")
        day = _parsed(DA, stamp[:8], key) if re.match(r"\d{8}", stamp) else None
        if day is not None:
            hour = stamp[8:10]
            if hour.isdigit() and int(hour) != start.hour:
                raise ValueError(f"{key} and StartTime disagree")
            return datetime.combine(day, start)
        same_day = datetime.combine(reference.date(), start)
        earlier = reference - same_day + timedelta(days=1)
        if earlier.total_seconds() <= _MAX_HALF_LIVES * half_life:
            raise ValueError(f"missing {key}, so the day of the injection is unknown")
        return same_day
    if full.tzinfo is not None:
        zone = str(header.get("TimezoneOffsetFromUTC", "") or "").strip()
        if zone:
            offset = _parsed(
                lambda text: datetime.strptime(text, "%z"), zone, "TimezoneOffsetFromUTC",
            )
            full = full.astimezone(offset.tzinfo)
        elif start is None:
            raise ValueError("missing TimezoneOffsetFromUTC for the time zone of the injection")
        full = full.replace(tzinfo=None)
    if start is not None and full.time().replace(microsecond=0) != start.replace(microsecond=0):
        raise ValueError("RadiopharmaceuticalStartDateTime and StartTime disagree")
    return full


def is_fdg_name(name: str) -> bool:
    """Recognize FDG with an optional fluorine-18 prefix or suffix, including DICOM notation."""
    normalized = unicodedata.normalize("NFKC", name).upper()
    return _FDG.fullmatch(re.sub(r"[\W_]+", "", normalized)) is not None


def _nuclides(text: str) -> set[float]:
    """Return the half-lives of the nuclides that a tracer name states.

    Headers write a nuclide as ``F-18``, ``18F``, ``Fluorine 18``, ``^18^Fluorine`` or
    ``¹⁸F``, and join it to the compound as in ``F18FDG``, ``NaF-18`` or ``18-FDOPA``.
    """
    text = unicodedata.normalize("NFKC", text)
    found: set[float] = set()
    for (element, symbol, mass), value in _HALF_LIVES_S.items():
        # A capital starts a symbol inside a word. "PSMA-11 cold kit" names no carbon-11.
        exact = f"(?:{symbol.capitalize()}|{symbol.upper()})"
        name = rf"(?i:{element}|{symbol})"
        if re.search(
            rf"(?<![A-Za-z]){name}[\W_]*{mass}(?!\d)|{exact}-?{mass}(?!\d)"
            rf"|(?<!\d){mass}(?:(?i:{symbol})|-{exact}|[\W_]*{name}(?![A-Za-z0-9]))", text,
        ):
            found.add(value)
    return found or ({_HALF_LIVES_S["fluorine", "f", 18]} if is_fdg_name(text) else set())


def _named_half_lives(agent: Dataset) -> list[set[float]]:
    """Return the half-lives that each name or code of the tracer allows."""
    names = [str(agent.get("Radiopharmaceutical", "") or "")]
    for key in ("RadionuclideCodeSequence", "RadiopharmaceuticalCodeSequence"):
        for code in cast("Sequence[Dataset]", agent.get(key) or ()):
            names.append(str(code.get("CodeMeaning", "") or ""))
            if (code.get("CodingSchemeDesignator"), code.get("CodeValue")) in FDG_CODES:
                names.append("FDG")
    return [found for name in names if (found := _nuclides(name))]


def _half_life(agent: Dataset) -> float:
    """Return the half-life in seconds, which must be that of the named or a known nuclide."""
    value = _positive(agent, "RadionuclideHalfLife")

    def fits(known: Iterable[float]) -> bool:
        return any(math.isclose(value, item, rel_tol=0.03) for item in known)

    if not fits(_HALF_LIVES_S.values()):
        raise ValueError("RadionuclideHalfLife is not that of a known PET nuclide in seconds")
    # A name and a code can contradict each other, so the half-life must fit every one.
    if not all(fits(named) for named in _named_half_lives(agent)):
        raise ValueError("RadionuclideHalfLife is not that of the named tracer")
    return value


def _require_scan_start(headers: Sequence[Dataset], reference: datetime, half_life: float) -> None:
    """Refuse images that were decay-corrected to another time than ``reference``.

    ``DecayFactor`` is the correction applied to one image. It must lie between the decay from
    ``reference``, the assumed start of the scan, to the start and to the end of that image.
    A larger factor marks part of a longer scan, whose headers no longer hold its start.
    """
    for header in headers:
        if header.get("DecayFactor") is None:
            continue
        applied = _positive(header, "DecayFactor")
        begun = (_moment(header, "Acquisition") - reference).total_seconds()
        if applied * _DECAY_FACTOR_TOLERANCE < 2.0 ** (begun / half_life):
            raise ValueError("DecayFactor shows a correction to a later time than the series start")
        if (duration := header.get("ActualFrameDuration")) is None:
            continue
        ended = begun + float(duration) / 1000.0
        if applied > _DECAY_FACTOR_TOLERANCE * 2.0 ** (ended / half_life):
            raise ValueError("DecayFactor shows that the scan started before this series does")


def _require_plain_pixels(header: Dataset, slope: float) -> None:
    """Refuse a file whose padding would become uptake after rescaling."""
    padding = header.get("PixelPaddingValue")
    if padding is None:
        return
    # Padding is harmless only when it is the single value that means no uptake. Decimal
    # slopes such as 0.001 leave a rounding error there.
    offset = -float(header.get("RescaleIntercept") or 0.0)
    empty = math.isclose(float(padding) * slope, offset, rel_tol=1e-6)
    if not empty or header.get("PixelPaddingRangeLimit", padding) != padding:
        raise ValueError("PixelPaddingValue marks voxels that would become uptake")


def require_suv_pixels(files: Sequence[str]) -> None:
    """Check that the rescaled values of a series already in SUV are SUV everywhere.

    Raises:
        ValueError: A ``RescaleSlope`` is not positive or padding would become uptake.
    """
    from pydicom.filereader import dcmread

    for name in files:
        header = dcmread(name, specific_tags=_TAGS, stop_before_pixels=True)
        # Derived SUV series can omit the slope, which then changes nothing.
        absent = header.get("RescaleSlope") is None
        _require_plain_pixels(header, 1.0 if absent else _positive(header, "RescaleSlope"))


def require_plausible_suv(peak: float) -> None:
    """Refuse a largest voxel that no SUV image reaches."""
    if peak > _MAX_PLAUSIBLE_SUV:
        raise ValueError(f"values reach {peak:,.0f}, too high for SUV")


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
        _require_plain_pixels(header, _positive(header, "RescaleSlope"))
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
    if not _MIN_WEIGHT_KG <= weight <= _MAX_WEIGHT_KG:
        size = "small" if weight < _MIN_WEIGHT_KG else "large"
        raise ValueError(f"PatientWeight is too {size} to be in kg")
    correction = _text(first, "DecayCorrection").upper()
    if correction == "ADMIN":
        return SuvScale(weight * 1000.0 / dose, 0.0)
    if correction != "START":
        raise ValueError("DecayCorrection must be START or ADMIN")
    half_life = _half_life(agents[0])
    acquired = min(_moment(header, "Acquisition") for header in headers)
    reference = min(_moment(first, "Series"), acquired)
    _require_scan_start(headers, reference, half_life)
    elapsed = (reference - _injection(agents[0], first, reference, half_life)).total_seconds()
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
    description. A full read also checks the largest voxel, which reveals activity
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
    tagged = note == nifti_label("SUV")
    if note.startswith(_NOTE) and not tagged:
        raise ValueError(f"values are {note.removeprefix(_NOTE)}, not SUV")
    if header_only:
        return tagged
    check_budget("PET", math.prod(image.shape) * image.get_data_dtype().itemsize)
    # fmax skips NaN, which some converters write outside the body.
    peak = float(np.fmax.reduce(np.asanyarray(image.dataobj), axis=None, initial=0.0))
    try:
        require_plausible_suv(peak)
    except ValueError as error:
        raise ValueError(
            f"{error} and typical of Bq/mL. Convert the DICOM series with convert_dicom, "
            "which writes SUV"
        ) from None
    return True


__all__ = [
    "FDG_CODES", "PetUnits", "SuvScale", "is_fdg_name", "nifti_label", "require_plausible_suv",
    "require_suv", "require_suv_pixels", "stored_units", "suv_scale",
]

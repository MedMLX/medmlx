"""Synthetic DICOM volumes for discovery and preparation tests."""

from __future__ import annotations

import math
from pathlib import Path

import highdicom as hd
import numpy as np
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.filereader import dcmread
from pydicom.uid import (
    UID,
    CTImageStorage,
    ExplicitVRLittleEndian,
    MRImageStorage,
    PositronEmissionTomographyImageStorage,
    generate_uid,
)


def read_seg(path: Path) -> hd.seg.Segmentation:
    return hd.seg.Segmentation.from_dataset(dcmread(path))


def ct_image(
    study_uid: str, series_uid: str, rows: int, cols: int, *, sop_class: UID = CTImageStorage,
) -> Dataset:
    """Return a signed 16-bit CT header with a new instance UID and no geometry or pixels."""
    image = Dataset()
    image.file_meta = FileMetaDataset()
    image.file_meta.MediaStorageSOPClassUID = image.SOPClassUID = sop_class
    image.file_meta.MediaStorageSOPInstanceUID = image.SOPInstanceUID = generate_uid()
    image.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    image.StudyInstanceUID = study_uid
    image.SeriesInstanceUID = series_uid
    image.Modality = "CT"
    image.ImageType = ["ORIGINAL", "PRIMARY", "AXIAL"]
    image.Rows = rows
    image.Columns = cols
    image.BitsAllocated = image.BitsStored = 16
    image.HighBit = 15
    image.PixelRepresentation = 1
    image.SamplesPerPixel = 1
    image.PhotometricInterpretation = "MONOCHROME2"
    return image


def write_ct_stack(
    folder: Path,
    *,
    num_slices: int = 4,
    rows: int = 10,
    cols: int = 12,
    row_spacing: float = 0.8,
    col_spacing: float = 1.2,
    slice_spacing: float = 2.5,
    angle_deg: float = 0.0,
    include_for_uid: bool = True,
    include_thickness: bool = True,
    series_uid: str | None = None,
    study_uid: str | None = None,
    for_uid: str | None = None,
    prefix: str = "slice",
    suffix: str = ".dcm",
    stored_value: int | None = None,
    **attributes: object,
) -> tuple[str, str, str, list[str]]:
    """Write a classic CT series with exact controllable oblique geometry.

    Pixels hold ``stored_value``, or ten times the slice index when it is omitted.
    """
    folder.mkdir(parents=True, exist_ok=True)
    study_uid = study_uid or str(generate_uid())
    series_uid = series_uid or str(generate_uid())
    for_uid = for_uid or str(generate_uid())
    theta = math.radians(angle_deg)
    row_cos = np.array([math.cos(theta), math.sin(theta), 0.0], dtype=np.float64)
    col_cos = np.array([-math.sin(theta), math.cos(theta), 0.0], dtype=np.float64)
    normal = np.cross(row_cos, col_cos)
    origin = np.array([-15.0, 22.0, -40.0], dtype=np.float64)
    sop_uids: list[str] = []
    for idx in range(num_slices):
        image = ct_image(study_uid, series_uid, rows, cols)
        sop_uids.append(str(image.SOPInstanceUID))
        if include_for_uid:
            image.FrameOfReferenceUID = for_uid
        image.SeriesDescription = "Test CT"
        image.SeriesNumber = 4
        image.InstanceNumber = idx + 1
        image.RescaleIntercept = 0
        image.RescaleSlope = 1
        image.PixelSpacing = [row_spacing, col_spacing]
        image.ImageOrientationPatient = [*row_cos.tolist(), *col_cos.tolist()]
        image.ImagePositionPatient = (origin + idx * slice_spacing * normal).tolist()
        if include_thickness:
            image.SliceThickness = slice_spacing
        value = idx * 10 if stored_value is None else stored_value
        image.PixelData = np.full((rows, cols), value, dtype=np.int16).tobytes()
        for key, attribute in attributes.items():
            setattr(image, key, attribute)
        image.save_as(folder / f"{prefix}-{idx:03d}{suffix}", enforce_file_format=True)
    return study_uid, series_uid, for_uid, sop_uids


def write_series(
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

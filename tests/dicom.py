"""Synthetic DICOM volumes for discovery and preparation tests."""

from __future__ import annotations

from pathlib import Path

from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import (
    CTImageStorage,
    ExplicitVRLittleEndian,
    MRImageStorage,
    PositronEmissionTomographyImageStorage,
)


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

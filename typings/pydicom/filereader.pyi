"""Portion of the pydicom 3 file reader used for enhanced DICOM geometry."""

from os import PathLike

from pydicom.dataset import FileDataset

def dcmread(
    fp: str | PathLike[str], *, stop_before_pixels: bool = False,
    specific_tags: list[str] | None = None,
) -> FileDataset: ...

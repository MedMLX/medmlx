"""Nibabel 5.4 NIfTI surface used by medmlx-convert."""

from os import PathLike
from typing import Protocol, Self

import numpy as np
from numpy.typing import NDArray

type FileSpec = str | PathLike[str]

class FileBasedImage: ...

class _ImageData(Protocol):
    def __array__(self) -> NDArray[np.generic]: ...
    def __getitem__(self, key: tuple[slice | int, ...], /) -> NDArray[np.generic]: ...

class Nifti1Image(FileBasedImage):
    @classmethod
    def from_filename(cls, filename: FileSpec) -> Self: ...
    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def dataobj(self) -> _ImageData: ...

def load(filename: FileSpec) -> FileBasedImage: ...

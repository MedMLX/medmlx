"""Bound the public RadImageNet Keras release before deserializing its HDF5 model."""

from __future__ import annotations

import os
import shutil
import tempfile
import zipfile
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, BinaryIO

DRIVE_ID = "1UgYviv2K6QPM1SCexqqab5-yTgwoAFEc"
MEMBER = Path("RadImageNet_models/RadImageNet-ResNet50_notop.h5")
ARCHIVE_BYTES = 1_821_860_458
MODEL_BYTES = 94_852_768


class BoundedWriter:
    """Bound the exact byte size written to private staging."""

    def __init__(self, output: BinaryIO, size: int) -> None:
        self.output = output
        self.remaining = size

    def write(self, chunk: bytes) -> int:
        if len(chunk) > self.remaining:
            raise ValueError("RadImageNet artifact exceeds its published size")
        self.output.write(chunk)
        self.remaining -= len(chunk)
        return len(chunk)

    def verify(self) -> None:
        if self.remaining:
            raise ValueError("RadImageNet artifact size differs from the published release")


def _copy_model(source: IO[bytes], target: Path) -> None:
    with target.open("xb") as output:
        writer = BoundedWriter(output, MODEL_BYTES)
        shutil.copyfileobj(source, writer)
        writer.verify()


@contextmanager
def verified_checkpoint(checkpoint: Path) -> Generator[Path]:
    """Yield a size-bounded private copy to the independent TensorFlow oracle."""
    with tempfile.TemporaryDirectory() as directory:
        model = Path(directory) / MEMBER.name
        with checkpoint.open("rb") as source:
            _copy_model(source, model)
        yield model


@contextmanager
def release_checkpoint(cache: Path, download: Callable[[BoundedWriter], None]) -> Generator[Path]:
    """Load a size-bounded cache entry or extract the model from the public ZIP."""
    checkpoint = cache / MEMBER
    if checkpoint.is_file():
        with verified_checkpoint(checkpoint) as model:
            yield model
        return
    with tempfile.TemporaryDirectory() as directory:
        archive = Path(directory) / "release.zip"
        with archive.open("xb") as output:
            writer = BoundedWriter(output, ARCHIVE_BYTES)
            cached_zip = cache / "models.zip"
            if cached_zip.is_file():
                with cached_zip.open("rb") as source:
                    shutil.copyfileobj(source, writer)
            else:
                download(writer)
            writer.verify()
        model = Path(directory) / MEMBER.name
        with zipfile.ZipFile(archive) as zipped, zipped.open(MEMBER.as_posix()) as source:
            _copy_model(source, model)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=checkpoint.parent) as staging:
            staged = Path(staging) / MEMBER.name
            shutil.copyfile(model, staged)
            os.replace(staged, checkpoint)
        yield model

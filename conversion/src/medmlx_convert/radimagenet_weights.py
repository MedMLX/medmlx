"""Verify the public RadImageNet Keras release before deserializing its HDF5 model."""

from __future__ import annotations

import hashlib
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
# Google Drive's sha256Checksum for the original public archive. The HDF5 pin
# identifies the named member of that verified archive for offline conversions.
ARCHIVE_SHA256 = "0bc67289d85713b8982b5505ba37f146102a92a8f591bf41dcb07dd05650bc43"
ARCHIVE_BYTES = 1_821_860_458
MODEL_SHA256 = "1f1d1c9fe6ab6980daa5e528145fe0db249c55415f8b3e1f3e3b1624d184f159"
MODEL_BYTES = 94_852_768


class VerifiedWriter:
    """Bound and hash exactly the bytes written to private staging."""

    def __init__(self, output: BinaryIO, size: int) -> None:
        self.output = output
        self.remaining = size
        self.digest = hashlib.sha256()

    def write(self, chunk: bytes) -> int:
        if len(chunk) > self.remaining:
            raise ValueError("RadImageNet artifact exceeds its published size")
        self.output.write(chunk)
        self.digest.update(chunk)
        self.remaining -= len(chunk)
        return len(chunk)

    def verify(self, expected: str) -> None:
        if self.remaining or self.digest.hexdigest() != expected:
            raise ValueError("RadImageNet artifact differs from the pinned release")


def _copy_model(source: IO[bytes], target: Path) -> None:
    with target.open("xb") as output:
        writer = VerifiedWriter(output, MODEL_BYTES)
        shutil.copyfileobj(source, writer)
        writer.verify(MODEL_SHA256)


@contextmanager
def verified_checkpoint(checkpoint: Path) -> Generator[Path]:
    """Yield the verified private copy to the independent TensorFlow oracle."""
    with tempfile.TemporaryDirectory() as directory:
        model = Path(directory) / MEMBER.name
        with checkpoint.open("rb") as source:
            _copy_model(source, model)
        yield model


@contextmanager
def release_checkpoint(cache: Path, download: Callable[[VerifiedWriter], None]) -> Generator[Path]:
    """Load a verified cache entry or extract the model from the pinned public ZIP."""
    checkpoint = cache / MEMBER
    if checkpoint.is_file():
        with verified_checkpoint(checkpoint) as model:
            yield model
        return
    with tempfile.TemporaryDirectory() as directory:
        archive = Path(directory) / "release.zip"
        with archive.open("xb") as output:
            writer = VerifiedWriter(output, ARCHIVE_BYTES)
            cached_zip = cache / "models.zip"
            if cached_zip.is_file():
                with cached_zip.open("rb") as source:
                    shutil.copyfileobj(source, writer)
            else:
                download(writer)
            writer.verify(ARCHIVE_SHA256)
        model = Path(directory) / MEMBER.name
        with zipfile.ZipFile(archive) as zipped, zipped.open(MEMBER.as_posix()) as source:
            _copy_model(source, model)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=checkpoint.parent) as staging:
            staged = Path(staging) / MEMBER.name
            shutil.copyfile(model, staged)
            os.replace(staged, checkpoint)
        yield model

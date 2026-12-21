"""Memory-budget admission shared by the reader, preflight and output parsing."""

from __future__ import annotations

import gzip
import struct
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import pytest

pytest.importorskip("nibabel")

import nibabel as nib

from medmlx_core import budget
from medmlx_core.errors import InvalidInputError
from medmlx_core.volumes import NiftiHeader, inspect_volume, read_volume


class _NibabelIO(Protocol):
    def save(self, img: nib.Nifti1Image, filename: Path) -> None: ...


def write_nifti(
    path: Path, data: np.ndarray, *, zooms: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> None:
    image = nib.Nifti1Image(data, np.diag([*zooms, 1.0]))
    cast(NiftiHeader, image.header).set_xyzt_units("mm")
    cast(_NibabelIO, nib).save(image, path)


@pytest.mark.parametrize(
    ("text", "expected"),
    [("4096", 4096), ("64G", 64 << 30), ("64GiB", 64 << 30), ("512 MB", 512 << 20),
     ("1t", 1 << 40), ("unlimited", None), ("OFF", None)],
)
def test_parse_bytes_accepts_counts_binary_units_and_unlimited(
    text: str, expected: int | None,
) -> None:
    assert budget.parse_bytes(text) == expected


@pytest.mark.parametrize("text", ["0", "-1", "1.5G", "lots", "12X"])
def test_parse_bytes_rejects_other_text(text: str) -> None:
    with pytest.raises(InvalidInputError, match="MEDMLX_MAX_VOLUME_BYTES"):
        budget.parse_bytes(text)


def test_default_budget_is_half_of_physical_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(budget.VOLUME_BUDGET_VARIABLE, raising=False)
    monkeypatch.setattr(budget, "physical_memory_bytes", lambda: 128 << 30)
    assert budget.volume_budget_bytes() == 64 << 30
    budget.check_budget("image_path", 64 << 30)
    with pytest.raises(InvalidInputError, match=r"half of this machine's memory"):
        budget.check_budget("image_path", (64 << 30) + 1)
    monkeypatch.setattr(budget, "physical_memory_bytes", lambda: None)
    assert budget.volume_budget_bytes() == 8 << 30


def test_override_wins_and_is_named_in_the_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(budget.VOLUME_BUDGET_VARIABLE, "1M")
    with pytest.raises(InvalidInputError, match=r"^scan decoded volume requires 1048577 bytes"):
        budget.check_budget("scan", (1 << 20) + 1)
    monkeypatch.setenv(budget.VOLUME_BUDGET_VARIABLE, "unlimited")
    budget.check_budget("scan", 1 << 60)


def test_physical_memory_is_reported_on_this_host() -> None:
    total = budget.physical_memory_bytes()
    assert total is None or total >= 1 << 30


def test_inspect_volume_agrees_with_read_volume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = np.arange(60, dtype=np.int16).reshape(3, 4, 5)
    plain = tmp_path / "ct.nii"
    write_nifti(plain, data, zooms=(0.5, 0.5, 2.0))
    packed = tmp_path / "ct.nii.gz"
    packed.write_bytes(gzip.compress(plain.read_bytes()))
    for path in (plain, packed):
        info = inspect_volume(path)
        volume = read_volume(path)
        assert info.shape == volume.data.shape
        assert info.decoded_bytes == volume.data.nbytes
        np.testing.assert_array_equal(info.affine, volume.affine)
        assert info.zooms == volume.zooms
        assert inspect_volume(path, dtype=None).decoded_bytes == data.nbytes

    # The same budget decides both.
    monkeypatch.setenv(budget.VOLUME_BUDGET_VARIABLE, str(data.nbytes * 2 - 1))
    for check in (inspect_volume, read_volume):
        with pytest.raises(InvalidInputError, match="decoded volume"):
            check(packed)
    assert inspect_volume(packed, dtype=None).decoded_bytes == data.nbytes
    monkeypatch.delenv(budget.VOLUME_BUDGET_VARIABLE)

    # Header-decidable defects are rejected by both with the same message.
    truncated = tmp_path / "truncated.nii"
    truncated.write_bytes(plain.read_bytes()[:-2])
    singular = tmp_path / "singular.nii"
    blob = bytearray(plain.read_bytes())
    # NIfTI-1 srow_x, srow_y and srow_z start at byte 280; repeat one row.
    struct.pack_into("<12f", blob, 280, *((1.0, 0.0, 0.0, 0.0) * 3))
    singular.write_bytes(bytes(blob))
    four_d = tmp_path / "four_d.nii"
    write_nifti(four_d, np.zeros((2, 2, 2, 2), dtype=np.float32))
    for path in (truncated, singular, four_d):
        with pytest.raises(InvalidInputError) as read_error:
            read_volume(path)
        with pytest.raises(InvalidInputError) as inspect_error:
            inspect_volume(path)
        assert str(inspect_error.value) == str(read_error.value)

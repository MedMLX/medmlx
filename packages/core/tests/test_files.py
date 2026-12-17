"""Output publication and argument checks shared by every runtime."""

from __future__ import annotations

import errno
import os
import shutil
import stat
import subprocess
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from typing import cast

import pytest

from medmlx_core.errors import InvalidInputError
from medmlx_core.files import (
    input_channels,
    output_targets,
    publish,
    publish_new,
    publish_new_files,
    write_atomic,
)


@pytest.fixture(scope="module")
def exfat_mount(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """Mount a small exFAT disk image, which has no hard links."""
    folder = tmp_path_factory.mktemp("exfat")
    image, mount = folder / "volume.dmg", folder / "mount"
    mount.mkdir()
    try:
        for command in (
            ["create", "-size", "16m", "-fs", "ExFAT", "-volname", "medmlx", str(image)],
            ["attach", str(image), "-nobrowse", "-mountpoint", str(mount)],
        ):
            subprocess.run(["hdiutil", *command], check=True, capture_output=True)
    except (OSError, subprocess.CalledProcessError) as error:
        pytest.skip(f"cannot mount an exFAT disk image: {error}")
    try:
        yield mount
    finally:
        subprocess.run(
            ["hdiutil", "detach", str(mount), "-force"], check=True, capture_output=True,
        )
        image.unlink()


@pytest.fixture
def exfat_volume(exfat_mount: Path, tmp_path: Path) -> Iterator[Path]:
    """Provide an empty folder on the exFAT volume."""
    folder = exfat_mount / tmp_path.name
    folder.mkdir()
    yield folder
    shutil.rmtree(folder)


@pytest.fixture(params=["tmp_path", "exfat_volume"])
def volume(request: pytest.FixtureRequest) -> Path:
    """Run a test on the default volume and on one without hard links."""
    return cast(Path, request.getfixturevalue(cast(str, request.param)))


def _names(folder: Path) -> list[str]:
    """List file names without the ``._`` files macOS keeps on exFAT."""
    return sorted(path.name for path in folder.iterdir() if not path.name.startswith("._"))


def test_publish_restores_every_target_when_a_writer_fails(tmp_path: Path) -> None:
    mask, record = tmp_path / "mask.nii.gz", tmp_path / "record.json"
    mask.write_text("old mask")

    def fail(path: Path) -> None:
        path.write_text("partial")
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        publish({mask: lambda path: path.write_text("new mask"), record: fail})

    assert mask.read_text() == "old mask"
    assert not record.exists()
    assert [path.name for path in tmp_path.iterdir()] == ["mask.nii.gz"]


def test_publish_restores_replaced_targets_when_a_rename_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    mask, record = tmp_path / "mask.nii.gz", tmp_path / "record.json"
    mask.write_text("old mask")
    record.write_text("old record")
    replace = os.replace
    present: list[bool] = []

    def fail_on_record(source: Path, target: Path) -> None:
        # Fail the staged rename once; restoring the backup must still succeed.
        if target == record and Path(source).parent != tmp_path and not present:
            present.append(record.exists())
            raise OSError("rename failed")
        replace(source, target)

    monkeypatch.setattr(os, "replace", fail_on_record)
    with pytest.raises(OSError, match="rename failed"):
        publish({
            mask: lambda path: path.write_text("new"),
            record: lambda path: path.write_text("new"),
        })

    # A process killed at this point must still leave the earlier record.
    assert present == [True]
    assert (mask.read_text(), record.read_text()) == ("old mask", "old record")
    assert sorted(path.name for path in tmp_path.iterdir()) == ["mask.nii.gz", "record.json"]


def test_publish_keeps_backups_when_restoring_is_interrupted(
    volume: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    mask, stale = volume / "mask.nii.gz", volume / "old.npy"
    mask.write_text("first mask")
    stale.write_text("first stale")
    replace, unlink = os.replace, Path.unlink

    def interrupt_restore(source: Path, target: Path) -> None:
        if target == mask and source.name.startswith("backup-"):
            raise KeyboardInterrupt
        replace(source, target)

    def fail_removal(path: Path, missing_ok: bool = False) -> None:
        if path == stale:
            raise OSError("removal failed")
        unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(os, "replace", interrupt_restore)
    monkeypatch.setattr(Path, "unlink", fail_removal)
    with pytest.raises(KeyboardInterrupt):
        publish({mask: lambda path: path.write_text("second")}, remove=(stale,))

    assert "first mask" in {path.read_text() for path in volume.glob(".medmlx-staging-*/backup-*")}


def test_write_atomic_without_overwrite_keeps_the_existing_file(volume: Path) -> None:
    receipt = volume / "receipt.json"
    staged: list[os.stat_result] = []

    def write(path: Path) -> None:
        path.write_text("ours")
        os.utime(path, ns=(10**18, 10**18))
        path.chmod(0o600)
        staged.append(path.stat())

    write_atomic(receipt, write, overwrite=False)
    published = receipt.stat()
    assert receipt.read_text() == "ours"
    # Completion receipts compare size and modification time.
    assert (published.st_mtime_ns, published.st_mode) == (staged[0].st_mtime_ns, staged[0].st_mode)

    with pytest.raises(FileExistsError):
        write_atomic(receipt, lambda path: path.write_text("again"), overwrite=False)
    assert receipt.read_text() == "ours"
    assert _names(volume) == ["receipt.json"]


def test_write_atomic_lets_one_concurrent_writer_create_a_file(volume: Path) -> None:
    target = volume / "receipt.json"
    names = "abcdefgh"
    staged = Barrier(len(names))

    def compete(name: str) -> str | None:
        def write(path: Path) -> None:
            path.write_text(name)
            staged.wait(timeout=30)  # Publish together, after every writer has staged.

        try:
            write_atomic(target, write, overwrite=False)
        except FileExistsError:
            return None
        return name

    with ThreadPoolExecutor(len(names)) as pool:
        winners = [name for name in pool.map(compete, names) if name]

    assert winners == [target.read_text()]
    assert _names(volume) == ["receipt.json"]


def test_write_atomic_removes_a_partial_copy_when_the_disk_fills(exfat_volume: Path) -> None:
    free = shutil.disk_usage(exfat_volume).free

    with pytest.raises(OSError, match="No space left") as failure:
        # The staged file fits; its copy does not.
        write_atomic(
            exfat_volume / "mask.nii", lambda path: path.write_bytes(bytes(free * 2 // 3)),
            overwrite=False,
        )

    assert failure.value.errno == errno.ENOSPC
    assert _names(exfat_volume) == []


def test_publish_new_copies_on_volumes_without_hard_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_hard_links(*_args: object, follow_symlinks: bool = True) -> None:
        assert not follow_symlinks
        raise OSError(errno.ENOTSUP, "Operation not supported")

    monkeypatch.setattr(os, "link", no_hard_links)
    first, second, target = tmp_path / "first", tmp_path / "second", tmp_path / "target"
    first.write_text("first")
    second.write_text("second")

    publish_new(first, target)
    assert target.read_text() == "first"

    with pytest.raises(FileExistsError):
        publish_new(second, target)
    assert target.read_text() == "first"


def test_write_atomic_copy_fallback_preserves_writer_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_hard_links(*_args: object, follow_symlinks: bool = True) -> None:
        assert not follow_symlinks
        raise OSError(errno.ENOTSUP, "Operation not supported")

    def write(path: Path) -> None:
        path.write_text("receipt")
        path.chmod(0o644)

    monkeypatch.setattr(os, "link", no_hard_links)
    target = tmp_path / "receipt.json"
    previous_umask = os.umask(0o077)
    try:
        write_atomic(target, write, overwrite=False)
    finally:
        os.umask(previous_umask)

    assert stat.S_IMODE(target.stat().st_mode) == 0o644


def test_publish_replaces_removes_and_restores_on_each_volume(volume: Path) -> None:
    mask, record, stale = (volume / name for name in ("mask.nii.gz", "record.json", "old.npy"))
    for path in (mask, record, stale):
        path.write_text("first")
        os.utime(path, ns=(10**18, 10**18))
    earlier = {path: path.stat().st_mtime_ns for path in (mask, record, stale)}

    # The second writer creates no file, so its rename fails after the mask was replaced.
    with pytest.raises(FileNotFoundError):
        publish(
            {mask: lambda path: path.write_text("second"), record: lambda path: None},
            remove=(stale,),
        )
    assert {path: path.stat().st_mtime_ns for path in earlier} == earlier
    assert {path.read_text() for path in earlier} == {"first"}

    # A stale output listed twice is removed once.
    publish({mask: lambda path: path.write_text("second")}, remove=(stale, stale))
    assert (mask.read_text(), record.read_text()) == ("second", "first")
    assert _names(volume) == ["mask.nii.gz", "record.json"]
    # Both writers leave the mode to the umask.
    write_atomic(record, lambda path: path.write_text("third"))
    assert record.stat().st_mode == mask.stat().st_mode


def test_publish_replaces_targets_and_removes_stale_outputs(tmp_path: Path) -> None:
    mask, stale = tmp_path / "out" / "mask.nii.gz", tmp_path / "out" / "probabilities.npy"
    stale.parent.mkdir()
    stale.write_text("previous run")

    publish({mask: lambda path: path.write_text("mask")}, remove=(stale,))

    assert mask.read_text() == "mask"
    assert sorted(path.name for path in mask.parent.iterdir()) == ["mask.nii.gz"]


def test_publish_keeps_a_new_output_named_again_through_its_directory(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "out"
    directory.mkdir()
    alias = tmp_path / "link"
    alias.symlink_to(directory, target_is_directory=True)
    mask = directory / "mask.nii.gz"
    mask.write_text("old")
    stale = directory / "stale"
    stale.symlink_to(mask)
    publish({mask: lambda path: path.write_text("new")}, remove=(alias / mask.name, stale))
    assert mask.read_text() == "new"
    assert not stale.is_symlink()


def test_output_targets_distinguishes_hard_links_and_unwritten_outputs(tmp_path: Path) -> None:
    scan = tmp_path / "scan.nii.gz"
    scan.write_bytes(b"scan")
    hard_link = tmp_path / "copy.nii.gz"
    hard_link.hardlink_to(scan)
    link = tmp_path / "pending"
    link.symlink_to(tmp_path / "new.nii.gz")
    with pytest.raises(InvalidInputError, match="would replace input"):
        output_targets(tmp_path, {"mask": hard_link.name}, overwrite=True, inputs=iter([scan]))
    for names in ((scan.name, hard_link.name), ("new.nii.gz", link.name)):
        with pytest.raises(InvalidInputError, match="same file"):
            output_targets(tmp_path, {"image": names[0], "mask": names[1]}, overwrite=True)
    with pytest.raises(InvalidInputError, match="overwrite=True"):
        output_targets(tmp_path, {"mask": link.name}, overwrite=False)


def test_output_targets_allows_replacing_a_circular_leaf_only(tmp_path: Path) -> None:
    leaf = tmp_path / "mask"
    leaf.symlink_to(leaf)
    targets = output_targets(tmp_path, {"mask": "mask"}, overwrite=True)
    publish({targets["mask"]: lambda path: path.write_text("new")})
    assert leaf.read_text() == "new"


def test_output_targets_checks_nested_destinations_before_writing(tmp_path: Path) -> None:
    root = tmp_path / "run"
    root.mkdir()
    (root / "outside").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(InvalidInputError, match="inside output_dir"):
        output_targets(root, {"mask": "outside/mask.nii.gz"}, overwrite=True)
    for names in (("mask", "mask/sub"), ("mask/sub", "mask")):
        with pytest.raises(InvalidInputError, match="directory"):
            output_targets(root, {"a": names[0], "b": names[1]}, overwrite=True)
    (root / "dangling").symlink_to(root / "missing", target_is_directory=True)
    (root / "circular").symlink_to(root / "circular", target_is_directory=True)
    for parent in ("dangling", "circular"):
        with pytest.raises(InvalidInputError, match="directory"):
            output_targets(root, {"mask": f"{parent}/sub/mask.nii.gz"}, overwrite=True)
        with pytest.raises(InvalidInputError, match="directory"):
            output_targets(root / parent, {"mask": "mask.nii.gz"}, overwrite=True)
    (root / "record").write_text("existing file")
    with pytest.raises(InvalidInputError, match="directory"):
        output_targets(root, {"mask": "record/mask.nii.gz"}, overwrite=True)
    assert output_targets(root, {"ok": "nested/result.nii.gz"}, overwrite=True) == {
        "ok": root / "nested" / "result.nii.gz",
    }


def test_output_targets_refuses_existing_outputs_and_input_aliases(tmp_path: Path) -> None:
    image = tmp_path / "ct.nii.gz"
    image.write_text("ct")

    with pytest.raises(InvalidInputError, match="pass overwrite=True"):
        output_targets(tmp_path, {"mask": "ct.nii.gz"}, overwrite=False)
    with pytest.raises(InvalidInputError, match="would replace input"):
        output_targets(tmp_path, {"mask": "ct.nii.gz"}, overwrite=True, inputs=[image])
    assert output_targets("~", {"mask": "m.nii.gz"}, overwrite=False) == {
        "mask": Path.home() / "m.nii.gz"
    }


@pytest.mark.parametrize("name", ["", ".", "../mask.nii.gz", "/mask.nii.gz"])
def test_output_targets_requires_files_inside_output_dir(tmp_path: Path, name: str) -> None:
    with pytest.raises(InvalidInputError, match="inside output_dir"):
        output_targets(tmp_path / "run", {"mask": name}, overwrite=True)


def test_input_channels_requires_the_model_channels_by_name(tmp_path: Path) -> None:
    ct, pet = tmp_path / "ct.nii.gz", tmp_path / "pet.nii.gz"
    ct.write_text("ct")
    pet.write_text("pet")

    assert list(input_channels({"pet": pet, "ct": ct}, ("ct", "pet"))) == ["ct", "pet"]
    with pytest.raises(InvalidInputError, match="missing pet; unexpected suv"):
        input_channels({"ct": ct, "suv": pet}, ("ct", "pet"))


def test_failed_batch_preserves_a_concurrent_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    staged = tmp_path / "staged"
    staged.write_text("ours")
    target = tmp_path / "target"
    other = tmp_path / "other"
    other.write_text("competing output")
    occupied = tmp_path / "occupied"
    occupied.write_text("existing")
    link = os.link

    def replace_after_link(source: Path, dest: Path, *, follow_symlinks: bool) -> None:
        link(source, dest, follow_symlinks=follow_symlinks)
        if dest == target:
            os.replace(other, dest)

    monkeypatch.setattr(os, "link", replace_after_link)
    with pytest.raises(FileExistsError):
        publish_new_files({target: staged, occupied: staged})
    assert target.read_text() == "competing output"
    assert occupied.read_text() == "existing"

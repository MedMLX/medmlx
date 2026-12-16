"""Output publication and argument checks shared by every runtime."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from medmlx_core.errors import InvalidInputError
from medmlx_core.files import input_channels, output_targets, publish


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

    def fail_on_record(source: Path, target: Path) -> None:
        if target == record and Path(source).parent != tmp_path:
            raise OSError("rename failed")
        replace(source, target)

    monkeypatch.setattr(os, "replace", fail_on_record)
    with pytest.raises(OSError, match="rename failed"):
        publish({
            mask: lambda path: path.write_text("new"),
            record: lambda path: path.write_text("new"),
        })

    assert (mask.read_text(), record.read_text()) == ("old mask", "old record")
    assert sorted(path.name for path in tmp_path.iterdir()) == ["mask.nii.gz", "record.json"]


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

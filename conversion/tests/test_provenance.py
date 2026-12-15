"""Recipe provenance belongs to its checkout, independently of converter installation."""

import subprocess
import zipfile
from pathlib import Path

import pytest
import torch

from medmlx_convert.provenance import BuildSource, SourceKind, read_pinned_git_source
from medmlx_convert.sources import checkpoint_archive


def test_capture_records_the_recipe_checkout_and_local_changes(tmp_path: Path) -> None:
    project = tmp_path / "source project"
    recipe = project / "recipes" / "export.py"
    recipe.parent.mkdir(parents=True)
    recipe.write_text("print('source recipe')\n")

    def git(*arguments: str) -> str:
        return subprocess.run(
            ["git", "-C", str(project), *arguments], check=True,
            capture_output=True, text=True,
        ).stdout.strip()

    git("init", "--quiet")
    git("add", "recipes/export.py")
    git("-c", "user.name=Recipe Test", "-c", "user.email=recipe@example.invalid",
        "-c", "commit.gpgsign=false", "commit", "--quiet", "-m", "Source recipe")
    revision = git("rev-parse", "HEAD")

    source = BuildSource.capture(recipe, synthetic=True)
    assert source.recipe == "recipes/export.py"
    assert source.revision.repository == project.name
    assert source.revision.revision == revision
    assert source.revision.dirty is False

    recipe.write_text("print('modified source recipe')\n")
    pinned = read_pinned_git_source(recipe, revision=revision, path="recipes/export.py")
    assert pinned.text == "print('source recipe')\n"
    changed = BuildSource.capture(recipe, synthetic=True)
    assert changed.revision.revision == revision
    assert changed.revision.dirty is True
    declared = BuildSource.capture(
        recipe, recipe, origin="local fixture", unverified_checkpoint=True,
    )
    assert declared.kind == SourceKind.UNVERIFIED


def test_checkpoint_conversion_reads_the_archived_inference_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache = tmp_path / "cache"
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(cache))
    archives = cache / "nnunet-archives"
    archives.mkdir(parents=True)
    archive = archives / "fixture.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("model/plans.json", "{}")
        zipped.writestr("model/training-log.txt", "training")
    size = archive.stat().st_size
    for name in ("first", "second"):
        workspace = tmp_path / name
        workspace.mkdir()
        result = checkpoint_archive(
            "https://example.invalid/unused.zip", "fixture", workspace, archive_bytes=size,
        )
        assert [item.name for item in (result / "model").iterdir()] == ["plans.json"]
        assert (result / "model/plans.json").read_text() == "{}"
        (result / "model/plans.json").write_text("edited")

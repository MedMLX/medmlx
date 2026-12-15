"""Pinned upstream source fetched from GitHub, for packages that aren't installable as-is."""

import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path

import torch

_FULL_COMMIT = re.compile(r"[0-9a-f]{40}")
_GITHUB_REPOSITORY = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")


def checkpoint_archive(url: str, cache_key: str, workspace: Path, *, archive_bytes: int) -> Path:
    """Stage only inference files in a new private directory for each conversion.

    The published file size limits transfer and extraction. It cannot authenticate
    checkpoint identity, which the conversion records as unverified.
    """
    if not url.startswith("https://"):
        raise ValueError(f"Checkpoint download requires an https:// URL, got {url!r}")
    cache = Path(torch.hub.get_dir()) / "nnunet-archives"
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / f"{cache_key}.zip"
    if not archive.is_file():
        with tempfile.TemporaryDirectory(dir=cache) as staging:
            partial = Path(staging) / "download"
            with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as output:
                remaining = archive_bytes
                while chunk := response.read(min(remaining + 1, 1024 * 1024)):
                    if len(chunk) > remaining:
                        raise ValueError("Checkpoint archive exceeds the published size")
                    output.write(chunk)
                    remaining -= len(chunk)
                if remaining:
                    raise ValueError("Incomplete checkpoint archive")
            os.replace(partial, archive)
    root = workspace / "checkpoints"
    root.mkdir(mode=0o700)
    with archive.open("rb") as source:
        if os.fstat(source.fileno()).st_size != archive_bytes:
            raise ValueError("Checkpoint archive size differs from the release record")
        with zipfile.ZipFile(source) as zipped:
            remaining = 2 * archive_bytes
            for member in zipped.infolist():
                path = Path(member.filename)
                if path.name not in {"plans.json", "dataset.json", "checkpoint_final.pth"}:
                    continue
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"Unsafe checkpoint archive path: {path}")
                if member.file_size > remaining:
                    raise ValueError("Expanded checkpoint archive exceeds its byte budget")
                target = root / path
                target.parent.mkdir(parents=True, exist_ok=True)
                with zipped.open(member) as original, target.open("xb") as output:
                    while chunk := original.read(min(remaining + 1, 1024 * 1024)):
                        if len(chunk) > remaining:
                            raise ValueError("Expanded checkpoint archive exceeds its byte budget")
                        output.write(chunk)
                        remaining -= len(chunk)
    return root


def _verified_git_archive(repo: str, commit: str, archive: Path) -> None:
    """Rebuild source from validated Git objects, including on offline cache hits."""
    store = Path(torch.hub.get_dir()) / "git-packs" / repo
    store.mkdir(parents=True, exist_ok=True)
    pack = store / f"{commit}.pack"
    with tempfile.TemporaryDirectory() as tmp:
        git_dir = Path(tmp) / "objects.git"
        environment = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        environment["GIT_NO_REPLACE_OBJECTS"] = "1"
        subprocess.run(["git", "init", "--bare", "--quiet", str(git_dir)],
                       env=environment, check=True)
        git = ["git", "--no-replace-objects", "-C", str(git_dir)]
        if pack.is_file():
            with pack.open("rb") as source:
                subprocess.run([*git, "index-pack", "--stdin"], stdin=source, check=True,
                               stdout=subprocess.DEVNULL, env=environment)
            (git_dir / "shallow").write_text(commit + "\n")
        else:
            subprocess.run([*git, "-c", "fetch.fsckObjects=true", "fetch", "--quiet",
                            "--depth=1", "--no-tags", f"https://github.com/{repo}.git", commit],
                           check=True, env=environment)
        subprocess.run([*git, "fsck", "--strict", "--no-dangling", commit],
                       check=True, env=environment)
        subprocess.run([*git, "archive", "--format=tar", f"--output={archive}", commit],
                       check=True, env=environment)
        if not pack.exists():
            with tempfile.TemporaryDirectory(dir=store) as staging:
                temporary_pack = Path(staging) / "objects.pack"
                with temporary_pack.open("wb") as output:
                    subprocess.run([*git, "pack-objects", "--stdout", "--revs"],
                                   input=commit + "\n", stdout=output, text=True,
                                   check=True, env=environment)
                os.replace(temporary_pack, pack)


def _extract_source(
    archive: Path, root: Path, rename: Callable[[str], str | None],
) -> None:
    """Extract the selected regular files without trusting archive paths or links."""
    selected: set[str] = set()
    with tarfile.open(archive) as tar:
        for member in tar:
            if not member.isfile():
                continue
            target = rename(member.name)
            if target is None:
                continue
            relative = Path(target)
            normalized = relative.as_posix()
            if (
                not relative.parts
                or relative.is_absolute()
                or ".." in relative.parts
            ):
                raise ValueError(f"Unsafe source archive target: {target}")
            if normalized in selected:
                raise ValueError(f"Duplicate source archive target: {target}")
            source = tar.extractfile(member)
            if source is None:
                raise ValueError(f"Source archive member cannot be read: {member.name}")
            destination = root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            with source, destination.open("wb") as output:
                shutil.copyfileobj(source, output)
            selected.add(normalized)
    if not selected:
        raise ValueError("Pinned source selection did not contain any regular files")


def github_source(
    repo: str, commit: str, rename: Callable[[str], str | None], workspace: Path,
) -> Path:
    """Materialize selected files from a pinned Git tree in the caller's private workspace."""
    if not _GITHUB_REPOSITORY.fullmatch(repo) or any(p in {".", ".."} for p in repo.split("/")):
        raise ValueError(f"Invalid GitHub repository: {repo}")
    if not _FULL_COMMIT.fullmatch(commit):
        raise ValueError(f"GitHub source requires a full lowercase commit ID: {commit}")
    root = workspace / "source"
    root.mkdir(mode=0o700)
    archive = workspace / "git-source.tar"
    _verified_git_archive(repo, commit, archive)
    _extract_source(archive, root, rename)
    archive.unlink()
    return root

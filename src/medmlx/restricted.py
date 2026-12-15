"""Pinned filesystem capabilities for MCP restricted-root operations.

Restricted requests never hand a checked pathname to a later parser or worker.
Inputs are copied through descriptors opened beneath the pinned root, while
outputs are staged privately and published through parent descriptors retained
for the request's lifetime.
"""

from __future__ import annotations

import ctypes
import errno
import json
import os
import shutil
import stat
import sys
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast
from uuid import uuid4

from medmlx.payloads import JsonValue

_PATH_KEY_SUFFIXES = ("_path", "_paths", "_dir", "_dirs", "_file", "_files")
_PATH_KEYS = frozenset({"mask", "checkpoint"})
_OPEN_FLAGS = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
_SYMLINK_LIMIT = 40
# Darwin <sys/clonefile.h> flags: never follow symlinks and keep caller ownership.
_CLONE_NOFOLLOW = 0x0001
_CLONE_NOOWNERCOPY = 0x0002
_CLONE_FLAGS = _CLONE_NOFOLLOW | _CLONE_NOOWNERCOPY
_CLONE_FALLBACK_ERRNOS = frozenset({
    errno.EXDEV,
    errno.ENOTSUP,
    errno.EOPNOTSUPP,
    errno.EPERM,
    errno.EINVAL,
    errno.ENOSYS,
})


@cache
def _libc_fclonefileat() -> Callable[[int, int, bytes, int], int] | None:
    """Resolve Darwin ``fclonefileat`` once, or return None off macOS."""
    if sys.platform != "darwin":
        return None
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        fn = libc.fclonefileat
    except (OSError, AttributeError):
        return None
    fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
    fn.restype = ctypes.c_int
    return cast(Callable[[int, int, bytes, int], int], fn)


def _clone_fd_to_dir(src_fd: int, dst_dir_fd: int, name: str) -> bool:
    """Attempt an APFS copy-on-write clone from a pinned fd into a pinned directory.

    Returns True when cloned, or False when the host/filesystem requires streaming copy.
    Raises OSError on unexpected errors (such as ENOSPC or EEXIST).
    """
    fn = _libc_fclonefileat()
    if fn is None:
        return False
    ctypes.set_errno(0)
    rc = fn(src_fd, dst_dir_fd, os.fsencode(name), _CLONE_FLAGS)
    if rc == 0:
        return True
    err = ctypes.get_errno()
    if err in _CLONE_FALLBACK_ERRNOS:
        return False
    raise OSError(err, os.strerror(err), name)


class RestrictedPathError(OSError):
    """A path that cannot be represented safely beneath the restricted root."""


@dataclass(frozen=True, slots=True)
class _Occurrence:
    text: str
    output: bool


@dataclass(slots=True)
class _OutputTarget:
    relative: Path
    parent: int
    name: str
    stage: Path
    existed: bool
    original_files: dict[Path, tuple[int, int, int]]

    def close(self) -> None:
        with suppress(OSError):
            os.close(self.parent)


def is_path_key(key: str) -> bool:
    """Recognize provider path parameters at any nesting depth."""
    return key.endswith(_PATH_KEY_SUFFIXES) or key in _PATH_KEYS


def _map_paths(
    value: JsonValue, replace: Callable[[str, bool], str], *,
    check_all: bool = False, output: bool = False,
) -> JsonValue:
    """Map non-empty strings held by path-named keys, preserving the JSON shape."""
    if isinstance(value, str):
        return replace(value, output) if check_all and value.strip() else value
    if isinstance(value, list):
        return [
            _map_paths(item, replace, check_all=check_all, output=output)
            for item in value
        ]
    if isinstance(value, dict):
        mapped: dict[str, JsonValue] = {}
        for key, item in value.items():
            is_path = is_path_key(key)
            mapped[key] = _map_paths(
                item,
                replace,
                check_all=check_all or is_path,
                output=output or (is_path and key.startswith("output")),
            )
        return mapped
    return value


def path_arguments(arguments: dict[str, JsonValue], *, outputs: bool) -> list[Path]:
    """Collect the same nested input or output paths used for staging."""
    paths: list[Path] = []

    def collect(text: str, output: bool) -> str:
        if output == outputs:
            paths.append(Path(text).expanduser().resolve())
        return text

    _map_paths(arguments, collect)
    return paths


def _copy_json(value: JsonValue, replace: Callable[[str], str]) -> JsonValue:
    if isinstance(value, str):
        return replace(value)
    if isinstance(value, list):
        return [_copy_json(item, replace) for item in value]
    if isinstance(value, dict):
        return {key: _copy_json(item, replace) for key, item in value.items()}
    return value


def relative_values(value: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Make staged cohort paths portable across successive worker directories."""
    prefix = str(Path.cwd()) + os.sep

    def portable(text: str) -> str:
        # A literal ~ beneath the mirror must remain a relative name on replay.
        if text.startswith(prefix + "~"):
            return "./" + text[len(prefix):]
        return text.replace(prefix, "")

    return cast(dict[str, JsonValue], _copy_json(value, portable))


@dataclass(slots=True)
class _CopyBudget:
    """Bound private snapshot storage while traversing and copying open files."""

    remaining_bytes: int
    remaining_entries: int

    def copy(self, descriptor: int, destination: Path, size: int) -> None:
        if size > self.remaining_bytes:
            raise RestrictedPathError("Restricted input exceeds the staging byte limit")
        if self._clone(descriptor, destination):
            return
        with os.fdopen(os.dup(descriptor), "rb") as source, destination.open("wb") as target:
            while chunk := source.read(min(self.remaining_bytes + 1, 1024 * 1024)):
                if len(chunk) > self.remaining_bytes:
                    raise RestrictedPathError("Restricted input exceeds the staging byte limit")
                target.write(chunk)
                self.remaining_bytes -= len(chunk)

    def _clone(self, descriptor: int, destination: Path) -> bool:
        """Clone a pinned input fd into the private mirror, enforcing the byte budget."""
        parent_fd = os.open(
            destination.parent, os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW,
        )
        temp_name = f".clone-{uuid4().hex}"
        try:
            if not _clone_fd_to_dir(descriptor, parent_fd, temp_name):
                return False
            try:
                cloned_fd = os.open(
                    temp_name, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW, dir_fd=parent_fd,
                )
                try:
                    info = os.fstat(cloned_fd)
                    if not stat.S_ISREG(info.st_mode) or info.st_size > self.remaining_bytes:
                        raise RestrictedPathError("Restricted input exceeds the staging byte limit")
                    mode = stat.S_IMODE(info.st_mode) & 0o777
                    if (mode & 0o600) != 0o600:
                        os.fchmod(cloned_fd, mode | 0o600)
                finally:
                    os.close(cloned_fd)
                os.replace(temp_name, destination.name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
                self.remaining_bytes -= info.st_size
                return True
            except BaseException:
                with suppress(FileNotFoundError):
                    os.unlink(temp_name, dir_fd=parent_fd)
                raise
        finally:
            os.close(parent_fd)


class RestrictedRoot:
    """A server root held open as the authority for restricted path operations."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        try:
            self._descriptor = os.open(
                self.root, os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW,
            )
        except OSError as error:
            raise RestrictedPathError(f"Cannot pin restricted root {self.root}: {error}") from error

    def close(self) -> None:
        descriptor = self._descriptor
        if descriptor >= 0:
            self._descriptor = -1
            os.close(descriptor)

    def file_folders(self, directory: Path) -> Iterator[Path]:
        """Visit nonempty source folders under the pinned root without following nested links."""
        pending = [self._relative(str(directory))]
        while pending:
            relative = pending.pop()
            descriptor, resolved = self._open_relative(relative)
            children: list[Path] = []
            has_files = False
            try:
                with os.scandir(descriptor) as entries:
                    for entry in entries:
                        if entry.is_symlink():
                            raise RestrictedPathError("DICOM cohorts cannot contain symlinks")
                        if entry.is_dir(follow_symlinks=False):
                            children.append(resolved / entry.name)
                        else:
                            has_files = True
            finally:
                os.close(descriptor)
            pending.extend(sorted(children, reverse=True))
            if has_files:
                yield self.root / resolved

    def prepare(
        self, arguments: dict[str, JsonValue], workspace: Path, *, stage_outputs: bool = True,
        exclusive_outputs: bool = False,
        max_bytes: int = 32 * 1024**3, max_entries: int = 65536, flat_inputs: bool = False,
    ) -> RestrictedRequest:
        """Stage one request and retain every selected output parent until publication."""
        if self._descriptor < 0:
            raise RuntimeError("Restricted root is closed")
        budget = _CopyBudget(max_bytes, max_entries)
        occurrences: list[_Occurrence] = []

        def collect(text: str, output: bool) -> str:
            if text != text.strip():
                raise RestrictedPathError("Path arguments may not have surrounding whitespace")
            occurrences.append(_Occurrence(text, output))
            return text

        _map_paths(cast(JsonValue, arguments), collect)
        workspace.mkdir(mode=0o700)
        mirror = workspace / "root"
        mirror.mkdir(mode=0o700)
        resolved_occurrences: list[tuple[Path, Path] | None] = [None] * len(occurrences)
        requested_targets: dict[Path, _OutputTarget] = {}
        targets: dict[Path, _OutputTarget] = {}
        try:
            # With exclusive_outputs, fail on existing destinations before copying large inputs.
            # Otherwise stage inputs first so an input/output alias retains its contents.
            order = sorted(
                enumerate(occurrences),
                key=lambda item: not item[1].output if exclusive_outputs else item[1].output,
            )
            for index, occurrence in order:
                relative = self._relative(occurrence.text)
                if occurrence.output and not stage_outputs:
                    resolved = relative
                    stage = mirror / relative
                elif occurrence.output:
                    target = requested_targets.get(relative)
                    if target is None:
                        candidate = self._output_target(
                            relative, mirror, budget, exclusive=exclusive_outputs
                        )
                        target = targets.get(candidate.relative)
                        if target is None:
                            target = candidate
                            targets[target.relative] = target
                        else:
                            candidate.close()
                        requested_targets[relative] = target
                    resolved = target.relative
                    stage = target.stage
                else:
                    try:
                        descriptor, resolved = self._open_relative(relative)
                    except FileNotFoundError:
                        if stage_outputs:
                            raise
                        resolved = relative
                        stage = mirror / relative
                    else:
                        stage = mirror / resolved
                        try:
                            if stage_outputs:
                                self._copy_descriptor(
                                    descriptor, stage, resolved, set(), budget, flat=flat_inputs,
                                )
                            else:
                                self._stage_header(descriptor, stage)
                        finally:
                            os.close(descriptor)
                resolved_occurrences[index] = (resolved, stage)

            prepared: list[tuple[_Occurrence, Path, Path]] = []
            for index, occurrence in enumerate(occurrences):
                resolved = resolved_occurrences[index]
                if resolved is None:
                    raise RuntimeError("Restricted path preparation was incomplete")
                prepared.append((occurrence, resolved[0], resolved[1]))

            iterator = iter(prepared)
            exact: dict[str, str] = {}

            def replace(_text: str, _output: bool) -> str:
                occurrence, _resolved, stage = next(iterator)
                exact.setdefault(stage.as_posix(), occurrence.text)
                return stage.as_posix()

            staged = _map_paths(cast(JsonValue, arguments), replace)
            # Build canonical arguments in the same occurrence order without reopening paths.
            canonical_iterator = iter(prepared)

            def canonicalize(_text: str, _output: bool) -> str:
                _occurrence, resolved, _stage = next(canonical_iterator)
                return (self.root / resolved).as_posix()

            canonical = _map_paths(cast(JsonValue, arguments), canonicalize)
            return RestrictedRequest(
                root=self.root,
                workspace=workspace,
                workspace_root=mirror,
                arguments=cast(dict[str, JsonValue], staged),
                canonical_arguments=cast(dict[str, JsonValue], canonical),
                exact=exact,
                targets=list(targets.values()),
            )
        except BaseException:
            for target in targets.values():
                target.close()
            shutil.rmtree(workspace, ignore_errors=True)
            raise

    @staticmethod
    def _stage_header(descriptor: int, stage: Path) -> None:
        """Readiness uses file existence, directory type and at most the NIfTI header."""
        mode = os.fstat(descriptor).st_mode
        if stat.S_ISDIR(mode):
            stage.mkdir(parents=True, exist_ok=True)
            return
        if not stat.S_ISREG(mode):
            raise RestrictedPathError("Readiness requires a regular file or directory")
        stage.parent.mkdir(parents=True, exist_ok=True)
        with os.fdopen(os.dup(descriptor), "rb") as source:
            if stage.name.lower().endswith(".nii.gz"):
                # Preserve malformed headers for the normal readiness diagnostic.
                stage.write_bytes(source.read(64 * 1024))
            elif stage.name.lower().endswith(".nii"):
                stage.write_bytes(source.read(540))
            else:
                stage.touch()

    def _relative(self, text: str, *, base: Path = Path()) -> Path:
        if "\0" in text:
            raise RestrictedPathError("Path arguments may not contain NUL bytes")
        candidate = Path(text).expanduser()
        if candidate.is_absolute():
            normalized = Path(os.path.normpath(candidate))
            try:
                return normalized.relative_to(self.root)
            except ValueError as error:
                raise RestrictedPathError(
                    f"Path is outside the restricted root: {normalized}"
                ) from error
        combined = Path(os.path.normpath(base / candidate))
        if combined.is_absolute() or combined == Path("..") or ".." in combined.parts:
            raise RestrictedPathError(f"Path is outside the restricted root: {text}")
        return Path() if combined == Path(".") else combined

    def _link_relative(self, target: str, base: Path, remaining: Sequence[str]) -> Path:
        link = Path(target)
        if link.is_absolute():
            relative = self._relative(target)
        else:
            relative = self._relative(target, base=base)
        suffix = Path(*remaining)
        return self._relative((relative / suffix).as_posix())

    def _open_relative(self, relative: Path) -> tuple[int, Path]:
        """Open one existing object without following an unchecked link component."""
        pending = list(relative.parts)
        resolved = Path()
        descriptor = os.dup(self._descriptor)
        links = 0
        try:
            while pending:
                name = pending.pop(0)
                try:
                    child = os.open(name, _OPEN_FLAGS, dir_fd=descriptor)
                except OSError as error:
                    if error.errno != errno.ELOOP:
                        raise
                    links += 1
                    if links > _SYMLINK_LIMIT:
                        raise RestrictedPathError(
                            f"Too many symlinks beneath {self.root}"
                        ) from error
                    try:
                        target = os.readlink(name, dir_fd=descriptor)
                    except OSError as link_error:
                        raise RestrictedPathError(
                            f"Path changed while resolving {self.root / resolved / name}"
                        ) from link_error
                    replacement = self._link_relative(target, resolved, pending)
                    os.close(descriptor)
                    descriptor = os.dup(self._descriptor)
                    pending = list(replacement.parts)
                    resolved = Path()
                    continue
                info = os.fstat(child)
                if pending and not stat.S_ISDIR(info.st_mode):
                    os.close(child)
                    raise NotADirectoryError(self.root / resolved / name)
                os.close(descriptor)
                descriptor = child
                resolved /= name
            return descriptor, resolved
        except BaseException:
            os.close(descriptor)
            raise

    def _open_parent(self, relative: Path) -> tuple[int, Path]:
        """Open an output parent, creating missing ordinary directories beneath the root."""
        pending = list(relative.parts)
        resolved = Path()
        descriptor = os.dup(self._descriptor)
        links = 0
        try:
            while pending:
                name = pending.pop(0)
                try:
                    child = os.open(
                        name, _OPEN_FLAGS | os.O_DIRECTORY, dir_fd=descriptor,
                    )
                except FileNotFoundError:
                    os.mkdir(name, dir_fd=descriptor)
                    child = os.open(
                        name, _OPEN_FLAGS | os.O_DIRECTORY, dir_fd=descriptor,
                    )
                except OSError as error:
                    if error.errno not in (errno.ELOOP, errno.ENOTDIR):
                        raise
                    try:
                        info = os.stat(name, dir_fd=descriptor, follow_symlinks=False)
                    except OSError as stat_error:
                        raise RestrictedPathError(
                            f"Path changed while resolving {self.root / resolved / name}"
                        ) from stat_error
                    if not stat.S_ISLNK(info.st_mode):
                        raise
                    links += 1
                    if links > _SYMLINK_LIMIT:
                        raise RestrictedPathError(
                            f"Too many symlinks beneath {self.root}"
                        ) from error
                    try:
                        target = os.readlink(name, dir_fd=descriptor)
                    except OSError as link_error:
                        raise RestrictedPathError(
                            f"Path changed while resolving {self.root / resolved / name}"
                        ) from link_error
                    replacement = self._link_relative(target, resolved, pending)
                    os.close(descriptor)
                    descriptor = os.dup(self._descriptor)
                    pending = list(replacement.parts)
                    resolved = Path()
                    continue
                os.close(descriptor)
                descriptor = child
                resolved /= name
            return descriptor, resolved
        except BaseException:
            os.close(descriptor)
            raise

    def _output_target(
        self, relative: Path, mirror: Path, budget: _CopyBudget, *, exclusive: bool = False
    ) -> _OutputTarget:
        if not relative.parts:
            raise RestrictedPathError("The restricted root itself cannot be an output target")
        parent, resolved_parent = self._open_parent(relative.parent)
        name = relative.name
        links = 0
        try:
            while True:
                try:
                    info = os.stat(name, dir_fd=parent, follow_symlinks=False)
                except FileNotFoundError:
                    break
                if not stat.S_ISLNK(info.st_mode):
                    break
                links += 1
                if links > _SYMLINK_LIMIT:
                    raise RestrictedPathError(f"Too many symlinks beneath {self.root}")
                target = os.readlink(name, dir_fd=parent)
                resolved = self._link_relative(target, resolved_parent, ())
                if not resolved.parts:
                    raise RestrictedPathError(
                        "The restricted root itself cannot be an output target"
                    )
                following, resolved_parent = self._open_parent(resolved.parent)
                os.close(parent)
                parent = following
                name = resolved.name
            resolved = resolved_parent / name
            stage = mirror / resolved
            existed = False
            try:
                source = os.open(name, _OPEN_FLAGS, dir_fd=parent)
            except FileNotFoundError:
                pass
            else:
                if exclusive:
                    os.close(source)
                    raise FileExistsError(self.root / resolved)
                existed = True
                try:
                    self._copy_descriptor(source, stage, resolved, set(), budget)
                finally:
                    os.close(source)
            stage.parent.mkdir(parents=True, exist_ok=True)
            original_files: dict[Path, tuple[int, int, int]] = {}
            if existed:
                files = stage.rglob("*") if stage.is_dir() else (stage,)
                for item in files:
                    info = item.stat()
                    if stat.S_ISREG(info.st_mode):
                        original_files[item] = (info.st_ino, info.st_ctime_ns, info.st_size)
            return _OutputTarget(resolved, parent, name, stage, existed, original_files)
        except BaseException:
            os.close(parent)
            raise

    def _copy_descriptor(
        self, descriptor: int, destination: Path, logical: Path,
        ancestors: set[tuple[int, int]], budget: _CopyBudget, *, flat: bool = False,
    ) -> None:
        if budget.remaining_entries <= 0 or len(ancestors) > 128:
            raise RestrictedPathError("Restricted directory exceeds the staging entry limit")
        budget.remaining_entries -= 1
        info = os.fstat(descriptor)
        if stat.S_ISREG(info.st_mode):
            destination.parent.mkdir(parents=True, exist_ok=True)
            budget.copy(descriptor, destination, info.st_size)
            # Resumed cohorts compare size and mtime across private worker mirrors.
            os.utime(destination, ns=(info.st_atime_ns, info.st_mtime_ns))
            return
        if not stat.S_ISDIR(info.st_mode):
            raise RestrictedPathError(
                f"Unsupported file type beneath the restricted root: {logical}"
            )
        identity = (info.st_dev, info.st_ino)
        if identity in ancestors:
            raise RestrictedPathError(
                f"Directory symlink cycle beneath the restricted root: {logical}"
            )
        destination.mkdir(parents=True, exist_ok=True)
        nested = {*ancestors, identity}
        with os.scandir(descriptor) as entries:
            for entry in entries:
                if flat and entry.is_dir(follow_symlinks=False):
                    budget.remaining_entries -= 1
                    if budget.remaining_entries < 0:
                        raise RestrictedPathError("Restricted directory exceeds the entry limit")
                    continue
                name = entry.name
                child_logical = logical / name
                try:
                    child = os.open(name, _OPEN_FLAGS, dir_fd=descriptor)
                except OSError as error:
                    if error.errno != errno.ELOOP:
                        raise
                    target = os.readlink(name, dir_fd=descriptor)
                    child_relative = self._link_relative(target, logical, ())
                    child, child_logical = self._open_relative(child_relative)
                try:
                    if flat and stat.S_ISDIR(os.fstat(child).st_mode):
                        continue
                    self._copy_descriptor(child, destination / name, child_logical, nested, budget)
                finally:
                    os.close(child)


@dataclass(slots=True)
class RestrictedRequest:
    """Private path arguments and pinned publication targets for one operation."""

    root: Path
    workspace: Path
    workspace_root: Path
    arguments: dict[str, JsonValue]
    canonical_arguments: dict[str, JsonValue]
    exact: dict[str, str]
    targets: list[_OutputTarget]
    _closed: bool = False

    def publish_completed(self, progress: Path) -> None:
        """On interruption publish only checkpointed cases, never the active case."""
        directory = self.arguments.get("output_checkpoint_dir")
        cases = self.arguments.get("cases")
        if not isinstance(directory, str) or not isinstance(cases, list) or not progress.is_file():
            return
        targets = {Path(directory)}
        with progress.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                event = json.loads(line)
                index = event.get("index")
                if event.get("ok") and isinstance(index, int) and 0 <= index < len(cases):
                    case = cases[index]
                    if isinstance(case, dict):
                        targets.update(path_arguments(case, outputs=True))
        self.publish(only=targets)

    def publish(self, *, only: set[Path] | None = None) -> None:
        """Publish completed staged outputs without following a replaced target."""
        published_directories: list[Path] = []
        for target in sorted(self.targets, key=lambda item: len(item.relative.parts)):
            if only is not None and target.stage not in only:
                continue
            if any(target.stage.is_relative_to(path) for path in published_directories):
                continue
            try:
                info = target.stage.lstat()
            except FileNotFoundError:
                continue
            if stat.S_ISREG(info.st_mode):
                if target.original_files.get(target.stage) != (
                    info.st_ino, info.st_ctime_ns, info.st_size,
                ):
                    self._publish_file(target.stage, target.parent, target.name, target.existed)
            elif stat.S_ISDIR(info.st_mode):
                self._publish_directory(target)
                published_directories.append(target.stage)
            else:
                raise RestrictedPathError(f"Worker produced an unsupported output: {target.stage}")

    def restore_result(self, value: JsonValue) -> JsonValue:
        """Hide private staging names while preserving exact argument spellings in results."""
        mirror = self.workspace_root.as_posix()
        root = self.root.as_posix()

        def restore(text: str) -> str:
            if text in self.exact:
                return self.exact[text]
            if text.startswith(mirror + os.sep):
                for parent in Path(text).parents:
                    staged = str(parent)
                    if staged in self.exact:
                        return str(Path(self.exact[staged]) / text[len(staged) + 1:])
                return root + text[len(mirror):]
            return text

        return _copy_json(value, restore)

    def restore_canonical(self, value: JsonValue) -> JsonValue:
        """Replace private mirror paths with their canonical restricted-root spelling."""
        mirror = self.workspace_root.as_posix()
        root = self.root.as_posix()
        return _copy_json(
            value,
            lambda text: root + text[len(mirror):]
            if text == mirror or text.startswith(mirror + os.sep) else text,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for target in self.targets:
            target.close()
        shutil.rmtree(self.workspace, ignore_errors=True)

    @staticmethod
    def _publish_file(source: Path, parent: int, name: str, existed: bool) -> None:
        temporary = f".medmlx-{uuid4().hex}.tmp"
        src_fd = os.open(source, _OPEN_FLAGS)
        try:
            info = os.fstat(src_fd)
            if not stat.S_ISREG(info.st_mode):
                raise RestrictedPathError(f"Worker produced an unsupported output: {source}")
            mode = stat.S_IMODE(info.st_mode) & 0o777
            if _clone_fd_to_dir(src_fd, parent, temporary):
                tmp_fd = os.open(
                    temporary, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW, dir_fd=parent,
                )
                try:
                    os.fchmod(tmp_fd, mode)
                    os.utime(tmp_fd, ns=(info.st_atime_ns, info.st_mtime_ns))
                finally:
                    os.close(tmp_fd)
            else:
                descriptor = os.open(
                    temporary,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW,
                    mode,
                    dir_fd=parent,
                )
                try:
                    with (
                        os.fdopen(os.dup(src_fd), "rb") as reader,
                        os.fdopen(os.dup(descriptor), "wb") as writer,
                    ):
                        shutil.copyfileobj(reader, writer)
                    os.utime(descriptor, ns=(info.st_atime_ns, info.st_mtime_ns))
                finally:
                    os.close(descriptor)
            if existed:
                os.replace(temporary, name, src_dir_fd=parent, dst_dir_fd=parent)
            else:
                os.link(
                    temporary, name, src_dir_fd=parent, dst_dir_fd=parent,
                    follow_symlinks=False,
                )
                os.unlink(temporary, dir_fd=parent)
        finally:
            os.close(src_fd)
            with suppress(FileNotFoundError):
                os.unlink(temporary, dir_fd=parent)

    def _publish_directory(self, target: _OutputTarget) -> None:
        if target.existed:
            destination = os.open(
                target.name, _OPEN_FLAGS | os.O_DIRECTORY, dir_fd=target.parent,
            )
        else:
            os.mkdir(
                target.name, stat.S_IMODE(target.stage.stat().st_mode) & 0o777,
                dir_fd=target.parent,
            )
            destination = os.open(
                target.name, _OPEN_FLAGS | os.O_DIRECTORY, dir_fd=target.parent,
            )
        try:
            self._copy_output_directory(target.stage, destination, target.original_files)
        finally:
            os.close(destination)

    def _copy_output_directory(
        self, source: Path, destination: int, original_files: dict[Path, tuple[int, int, int]],
    ) -> None:
        for child in sorted(source.iterdir(), key=lambda item: item.name):
            info = child.lstat()
            if stat.S_ISLNK(info.st_mode):
                raise RestrictedPathError(f"Worker produced a symlink output: {child}")
            if stat.S_ISREG(info.st_mode):
                before = original_files.get(child)
                if before != (info.st_ino, info.st_ctime_ns, info.st_size):
                    self._publish_file(child, destination, child.name, before is not None)
                continue
            if not stat.S_ISDIR(info.st_mode):
                raise RestrictedPathError(f"Worker produced an unsupported output: {child}")
            try:
                nested = os.open(
                    child.name, _OPEN_FLAGS | os.O_DIRECTORY, dir_fd=destination,
                )
            except FileNotFoundError:
                os.mkdir(
                    child.name, stat.S_IMODE(info.st_mode) & 0o777, dir_fd=destination,
                )
                nested = os.open(
                    child.name, _OPEN_FLAGS | os.O_DIRECTORY, dir_fd=destination,
                )
            try:
                self._copy_output_directory(child, nested, original_files)
            finally:
                os.close(nested)


@contextmanager
def new_output_directory(
    path: Path, restricted: RestrictedRoot | None,
) -> Generator[tuple[Path, Path]]:
    """Only publish under a new output directory. Reported paths must survive staging."""
    if restricted is None:
        path.mkdir(mode=0o700, parents=True, exist_ok=False)
        try:
            yield path, path
        except BaseException:
            with suppress(OSError):
                path.rmdir()
            raise
        return
    with TemporaryDirectory(prefix="medmlx-manifest-") as workspace, closing(restricted.prepare(
        {"output_dir": str(path)}, Path(workspace) / "stage",
        exclusive_outputs=True, max_bytes=2 * 1024**3, max_entries=4098,
    )) as request:
        stage = Path(cast(str, request.arguments["output_dir"]))
        target = Path(cast(str, request.canonical_arguments["output_dir"]))
        if stage.exists():
            raise FileExistsError(target)
        stage.mkdir(mode=0o700)
        yield stage, target
        request.publish()

"""Build a cohort case list from files on disk that share a naming pattern."""

from __future__ import annotations

import os
import re
import unicodedata
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from typing import cast

from medmlx.payloads import JsonValue
from medmlx.restricted import is_path_key
from medmlx.validation import paths_outside

CASE = "{case}"
_SHOWN = 5


def _strings(value: JsonValue, name: str) -> Iterator[tuple[str, str]]:
    """Yield every string with its dotted argument name, such as ``image_paths.ct``."""
    if isinstance(value, str):
        yield name, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _strings(item, f"{name}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _strings(item, f"{name}[{index}]")


def _replace(value: JsonValue, change: Callable[[str], str]) -> JsonValue:
    if isinstance(value, str):
        return change(value)
    if isinstance(value, dict):
        return {key: _replace(item, change) for key, item in value.items()}
    if isinstance(value, list):
        return [_replace(item, change) for item in value]
    return value


def _names(folder: Path, pattern: str) -> set[str]:
    """Read case names from the entries of a folder that fit one level of a pattern."""
    before, *repeats = (re.escape(piece) for piece in pattern.split(CASE))
    expression = re.compile(before + "(?P<case>.+)" + "(?P=case)".join(repeats))
    with os.scandir(folder) as entries:
        matches = (
            expression.fullmatch(entry.name) for entry in entries
            if not entry.name.startswith(".")
        )
        return {match["case"] for match in matches if match}


def _natural(name: str) -> list[tuple[int, int, str]]:
    """Order ``scan2`` before ``scan10``."""
    return [
        (0, int(piece), "") if piece.isdecimal() else (1, 0, piece)
        for piece in re.split(r"(\d+)", name) if piece
    ]


def file_identity(path: str | Path) -> str:
    """Reduce a path to what a Mac disk compares: no ``..``, letter case or accent encoding."""
    return unicodedata.normalize("NFC", os.path.normpath(path)).casefold()


def _require_distinct_names(names: Iterable[str]) -> None:
    seen: dict[str, str] = {}
    for name in sorted(names):
        if (other := seen.setdefault(file_identity(name), name)) != name:
            raise ValueError(
                f"Case names {other!r} and {name!r} differ only in capitalization or character "
                "encoding. Spell each case the same way in every file name"
            )


def list_cases(
    arguments: Mapping[str, JsonValue], *, root: str | Path | None = None,
    skip_incomplete: bool = False, restrict_paths: bool = False,
) -> list[dict[str, JsonValue]]:
    """Return one case for each file or folder that fits the ``{case}`` patterns.

    Write a run's arguments once with ``{case}`` where the case name appears. Input paths
    are matched against the files on disk. Every other value, such as ``output_dir``, takes
    the name found there. The result is the ``cases`` argument of a cohort run, mask review
    or evaluation, in natural order of ``case_id``.

    ``{"image_path": "scans/{case}.nii.gz", "output_dir": "results/{case}"}`` lists every scan
    in ``scans``. A model with several channels can use
    ``{"image_paths": {"ct": "scans/{case}_0000.nii.gz", "pet": "scans/{case}_0001.nii.gz"}}``,
    and one folder per case is ``"{case}/{case}-t1.nii.gz"`` or a DICOM folder ``"dicom/{case}"``.

    Patterns can overlap, as ``{case}.nii.gz`` and ``{case}_mask.nii.gz`` do in one folder. A
    file that serves a complete case is then not listed as a case of its own.

    Args:
        arguments: One run's arguments with ``{case}`` in at least one input path.
        root: Folder that relative paths start from. Defaults to the current directory.
        skip_incomplete: Leave out cases that lack one of the input files. By default they
            raise an error that names the missing inputs.
        restrict_paths: Refuse to look at input paths that resolve outside ``root``.

    Raises:
        ValueError: No input path holds ``{case}``, nothing matches, an input is missing, one
            file fits two cases, or several cases would write to the same output.
        FileNotFoundError: A folder named in a pattern does not exist.
    """
    if "case_id" in arguments:
        raise ValueError("case_id comes from the {case} pattern, so leave it out")
    base = Path.cwd() if root is None else Path(root).expanduser().resolve()
    # Runs ignore spaces around a path, so look for the same files.
    template = {
        key: _replace(value, str.strip) if is_path_key(key) else value
        for key, value in arguments.items()
    }
    patterns: dict[str, str] = {}
    outputs: dict[str, str] = {}
    for key, value in template.items():
        if is_path_key(key):
            for name, text in _strings(value, key):
                if key.startswith("output"):
                    outputs[name] = text
                elif CASE in text:
                    patterns[name] = text
    if not patterns:
        raise ValueError(
            "Put {case} in an input path, for example image_path=scans/{case}.nii.gz"
        )

    def locate(pattern: str, case: str) -> Path:
        path = base / Path(pattern.replace(CASE, case)).expanduser()
        if restrict_paths and paths_outside({"input_path": str(path)}, base):
            raise ValueError(f"{pattern.replace(CASE, case)} leads outside the root")
        return path

    names: set[str] = set()
    for pattern in patterns.values():
        parts = Path(pattern).expanduser().parts
        level = next(index for index, part in enumerate(parts) if CASE in part)
        names |= _names(locate(str(Path(*parts[:level])), ""), parts[level])
    if not names:
        raise ValueError(f"No files match {', '.join(patterns.values())}")
    _require_distinct_names(names)

    files: dict[str, dict[str, Path]] = {}
    for case in sorted(names, key=lambda name: (_natural(name), name)):
        paths = {name: locate(pattern, case) for name, pattern in patterns.items()}
        files[case] = {name: path for name, path in paths.items() if path.exists()}
    complete = [case for case, found in files.items() if len(found) == len(patterns)]
    # Compare names, not the files behind links. DataLad and DVC link equal masks to one file.
    owners: dict[str, str] = {}
    for case in complete:
        for path in files[case].values():
            if (other := owners.setdefault(file_identity(path), case)) != case:
                raise ValueError(
                    f"{path.name} fits both case {other!r} and case {case!r}. Use a separate "
                    "folder for each input"
                )
    incomplete = [
        f"{case} ({', '.join(name for name in patterns if name not in found)})"
        for case, found in files.items() if len(found) < len(patterns)
        and not (found and all(file_identity(path) in owners for path in found.values()))
    ]
    if incomplete and not (skip_incomplete and complete):
        shown = "; ".join(incomplete[:_SHOWN])
        more = f"; and {len(incomplete) - _SHOWN} more" if len(incomplete) > _SHOWN else ""
        raise ValueError(
            f"{len(incomplete)} of {len(incomplete) + len(complete)} cases lack an input: "
            f"{shown}{more}. Add the files, or skip these cases (skip_incomplete)"
        )
    shared = [
        name for name, text in outputs.items()
        if len({file_identity(base / text.replace(CASE, case)) for case in complete})
        < len(complete)
    ]
    if shared:
        raise ValueError(f"Put {{case}} in {', '.join(shared)}, so each case has its own")
    return [
        {
            "case_id": case,
            **cast(dict[str, JsonValue], _replace(
                template, lambda text, case=case: text.replace(CASE, case),
            )),
        }
        for case in complete
    ]


__all__ = ["file_identity", "list_cases"]

#!/usr/bin/env python3
"""Check and tag MedMLX Hugging Face commits pinned in ``medmlx_core.weights``.

Default mode verifies that every pinned ``MedMLX/*`` revision resolves with a root
``config.json`` (required for Hugging Face download counts) and reports whether
``medmlx-core-<version>`` already points to that commit. For a repository
with several pins each tag ends in the full commit ID. Pass ``--apply`` after
cutting a ``medmlx-core`` release to create and verify those tags.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Mapping, Sequence
from importlib import import_module
from typing import Protocol, cast

import medmlx_core
from medmlx_core import weights as weights_module

_ORG_PREFIX = "MedMLX/"
_REVISION_RE = re.compile(r"[0-9a-f]{40}\Z")
_VERSION_RE = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+(?:[a-z0-9.-]*)\Z")


class _PinnedSource(Protocol):
    @property
    def repo(self) -> str: ...
    @property
    def revision(self) -> str | None: ...


class _Sibling(Protocol):
    @property
    def rfilename(self) -> str: ...


class _ModelInfo(Protocol):
    @property
    def siblings(self) -> Sequence[_Sibling] | None: ...


class _GitRefInfo(Protocol):
    @property
    def name(self) -> str: ...
    @property
    def target_commit(self) -> str: ...


class _GitRefs(Protocol):
    @property
    def tags(self) -> Sequence[_GitRefInfo]: ...


class _HubApi(Protocol):
    def model_info(self, repo_id: str, *, revision: str | None = None) -> _ModelInfo: ...
    def create_tag(
        self, repo_id: str, *, tag: str, revision: str | None = None, exist_ok: bool = False,
    ) -> object: ...
    def list_repo_refs(self, repo_id: str) -> _GitRefs: ...


def pinned_medmlx_repos(
    sources: Mapping[str, _PinnedSource] | None = None,
) -> dict[str, set[str]]:
    """Collect all distinct pinned commits for each ``MedMLX/*`` weight repository."""
    if sources is None:
        raw = vars(weights_module).get("_SOURCES")
        if not isinstance(raw, Mapping):
            raise RuntimeError("medmlx_core.weights._SOURCES is unavailable")
        sources = cast(Mapping[str, _PinnedSource], raw)

    revisions_by_repo: dict[str, set[str]] = {}
    for model_id, source in sorted(sources.items()):
        if not source.repo.startswith(_ORG_PREFIX):
            continue
        if source.revision is None or not _REVISION_RE.fullmatch(source.revision):
            raise ValueError(
                f"{model_id} ({source.repo}) must pin a 40-hex commit revision; "
                f"got {source.revision!r}"
            )
        revisions_by_repo.setdefault(source.repo, set()).add(source.revision)
    return revisions_by_repo


def verify_config_json(api: _HubApi, pins: Mapping[str, set[str]]) -> list[str]:
    """Return errors for any pinned commit missing root ``config.json``."""
    errors: list[str] = []
    for repo, revisions in sorted(pins.items()):
        for sha in sorted(revisions):
            info = api.model_info(repo, revision=sha)
            if not any(entry.rfilename == "config.json" for entry in info.siblings or ()):
                errors.append(f"{repo}@{sha[:10]}: missing root config.json")
    return errors


def tag_and_verify(
    api: _HubApi,
    pins: Mapping[str, set[str]],
    tag: str,
    *,
    apply: bool,
) -> tuple[list[str], list[str]]:
    """Check each repo once, creating its tags first only when requested."""
    ok_repos: list[str] = []
    problems: list[str] = []
    for repo, revisions in sorted(pins.items()):
        expected = {
            tag if len(revisions) == 1 else f"{tag}-{sha}": sha for sha in sorted(revisions)
        }
        if apply:
            for name, sha in expected.items():
                api.create_tag(repo_id=repo, tag=name, revision=sha, exist_ok=True)
        refs = api.list_repo_refs(repo_id=repo)
        by_name = {ref.name: ref.target_commit for ref in refs.tags}
        if expected.items() <= by_name.items():
            ok_repos.append(repo)
            continue
        for name, sha in expected.items():
            actual = by_name.get(name)
            if actual is None:
                problems.append(f"{repo}: missing tag {name} (expected {sha[:10]})")
            elif actual != sha:
                problems.append(f"{repo}: tag {name} points to {actual[:10]}, expected {sha[:10]}")
    return ok_repos, problems


class _HubModule(Protocol):
    def HfApi(self) -> _HubApi: ...


def _build_api() -> _HubApi:
    hub = cast(_HubModule, import_module("huggingface_hub"))
    return hub.HfApi()


def main(argv: Sequence[str] | None = None, api: _HubApi | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version",
        default=medmlx_core.__version__,
        help="medmlx-core version to tag (defaults to the installed medmlx-core version).",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Create missing tags on Hugging Face instead of running a read-only check.",
    )
    args = parser.parse_args(argv)
    version = cast(str, args.version).removeprefix("v")
    if not _VERSION_RE.fullmatch(version):
        print(f"error: invalid medmlx-core version: {args.version!r}", file=sys.stderr)
        return 2
    tag = f"medmlx-core-{version}"

    pins = pinned_medmlx_repos()
    hub_api = _build_api() if api is None else api

    config_errors = verify_config_json(hub_api, pins)
    if config_errors:
        for message in config_errors:
            print(f"ERROR: {message}", file=sys.stderr)
        print(
            f"Aborted: {len(config_errors)} pinned revision(s) lack root config.json.",
            file=sys.stderr,
        )
        return 1

    ok_repos, problems = tag_and_verify(hub_api, pins, tag, apply=cast(bool, args.apply))
    if problems:
        for message in problems:
            print(f"MISSING/MISMATCH: {message}", file=sys.stderr)
        action = "verify" if args.apply else "check"
        print(
            f"Failed {action} for {tag}: {len(ok_repos)}/{len(pins)} repos match.",
            file=sys.stderr,
        )
        return 1

    mode = "Tagged and verified" if args.apply else "Verified"
    print(f"{mode} {len(ok_repos)}/{len(pins)} MedMLX Hugging Face repos for {tag}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

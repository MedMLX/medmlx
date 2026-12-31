"""Tests for ``packages/core/scripts/tag_hf_pins.py``."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

_CORE_DIR = str(Path(__file__).resolve().parents[1])
if _CORE_DIR not in sys.path:
    sys.path.insert(0, _CORE_DIR)

from scripts import tag_hf_pins  # noqa: E402

SHA_A = "a" * 40
SHA_B = "b" * 40


@dataclass(frozen=True)
class _FakeSource:
    repo: str
    revision: str | None


@dataclass(frozen=True)
class _FakeSibling:
    rfilename: str


@dataclass(frozen=True)
class _FakeModelInfo:
    siblings: Sequence[_FakeSibling] | None


@dataclass(frozen=True)
class _FakeTag:
    name: str
    target_commit: str


@dataclass(frozen=True)
class _FakeRefs:
    tags: Sequence[_FakeTag]


class _FakeApi:
    def __init__(
        self,
        files_by_repo: dict[tuple[str, str], list[str]],
        initial_tags: dict[str, dict[str, str]] | None = None,
    ) -> None:
        self._files = files_by_repo
        self.tags: dict[str, dict[str, str]] = {
            repo: dict(tag_map) for repo, tag_map in (initial_tags or {}).items()
        }
        self.created: list[tuple[str, str, str]] = []

    def model_info(self, repo_id: str, *, revision: str | None = None) -> _FakeModelInfo:
        assert revision is not None
        files = self._files[(repo_id, revision)]
        return _FakeModelInfo(siblings=[_FakeSibling(name) for name in files])

    def create_tag(
        self, repo_id: str, *, tag: str, revision: str | None = None, exist_ok: bool = False,
    ) -> object:
        assert revision is not None
        self.created.append((repo_id, tag, revision))
        repo_tags = self.tags.setdefault(repo_id, {})
        if tag in repo_tags and not exist_ok:
            raise RuntimeError(f"tag {tag} exists")
        repo_tags.setdefault(tag, revision)
        return None

    def list_repo_refs(self, repo_id: str) -> _FakeRefs:
        repo_tags = self.tags.get(repo_id, {})
        return _FakeRefs(
            tags=[_FakeTag(name=name, target_commit=sha) for name, sha in sorted(repo_tags.items())]
        )


def test_pinned_medmlx_repos_deduplicates_and_skips_external() -> None:
    sources = {
        "m1": _FakeSource("MedMLX/radimagenet-mlx", SHA_A),
        "m2": _FakeSource("MedMLX/radimagenet-mlx", SHA_A),
        "m3": _FakeSource("MedMLX/totalsegmentator-mlx", SHA_B),
        "ext": _FakeSource("mlx-community/sam3-image", SHA_A),
    }
    assert tag_hf_pins.pinned_medmlx_repos(sources) == {
        "MedMLX/radimagenet-mlx": {SHA_A},
        "MedMLX/totalsegmentator-mlx": {SHA_B},
    }


def test_shared_repository_checks_and_tags_each_distinct_pin() -> None:
    sources = {
        "m1": _FakeSource("MedMLX/radimagenet-mlx", SHA_A),
        "m2": _FakeSource("MedMLX/radimagenet-mlx", SHA_B),
    }
    repo = "MedMLX/radimagenet-mlx"
    pins = tag_hf_pins.pinned_medmlx_repos(sources)
    api = _FakeApi({(repo, SHA_A): ["config.json"], (repo, SHA_B): []})
    assert tag_hf_pins.verify_config_json(api, pins) == [
        f"{repo}@{SHA_B[:10]}: missing root config.json",
    ]
    tag = "medmlx-core-0.3.4"
    assert tag_hf_pins.tag_and_verify(api, pins, tag, apply=True) == ([repo], [])
    assert api.tags[repo] == {f"{tag}-{sha}": sha for sha in (SHA_A, SHA_B)}


def test_verify_config_json_flags_missing_config() -> None:
    pins = {"MedMLX/ok-mlx": {SHA_A}, "MedMLX/missing-mlx": {SHA_B}}
    api = _FakeApi(
        {
            ("MedMLX/ok-mlx", SHA_A): ["config.json", "model.safetensors"],
            ("MedMLX/missing-mlx", SHA_B): ["model.safetensors"],
        }
    )
    errors = tag_hf_pins.verify_config_json(api, pins)
    assert errors == [f"MedMLX/missing-mlx@{SHA_B[:10]}: missing root config.json"]


def test_tag_and_verify_dry_run_vs_apply() -> None:
    pins = {"MedMLX/a-mlx": {SHA_A}, "MedMLX/b-mlx": {SHA_B}}
    api = _FakeApi(
        {
            ("MedMLX/a-mlx", SHA_A): ["config.json"],
            ("MedMLX/b-mlx", SHA_B): ["config.json"],
        },
        initial_tags={"MedMLX/a-mlx": {"medmlx-core-0.3.4": SHA_A}},
    )

    ok_dry, problems_dry = tag_hf_pins.tag_and_verify(
        api, pins, "medmlx-core-0.3.4", apply=False,
    )
    assert ok_dry == ["MedMLX/a-mlx"]
    assert problems_dry == [f"MedMLX/b-mlx: missing tag medmlx-core-0.3.4 (expected {SHA_B[:10]})"]
    assert api.created == []

    ok_apply, problems_apply = tag_hf_pins.tag_and_verify(
        api, pins, "medmlx-core-0.3.4", apply=True,
    )
    assert ok_apply == ["MedMLX/a-mlx", "MedMLX/b-mlx"]
    assert problems_apply == []
    assert len(api.created) == 2

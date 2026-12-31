"""Exercise the built hub with published, local-core, or local all-candidate wheels."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
_TEST_PACKAGES = ("pytest", "hypothesis")
_FULL_WORKFLOW_TESTS = (
    ROOT / "tests/test_compare_scans.py",
    ROOT / "tests/test_measure_seg.py",
    ROOT / "tests/test_pet.py",
)
_WHEEL_TESTS = (
    ROOT / "tests/test_dicom_run.py",
    ROOT / "tests/test_providers.py",
    ROOT / "tests/test_segment_radiomics.py",
)

_VERIFY_CANDIDATES_SCRIPT = """
import importlib.metadata as meta
import json
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

from packaging.utils import canonicalize_name
from packaging.version import Version

payload = json.loads(sys.argv[1])
expected = payload["expected"]
allowed_providers = set(payload["provider_dirs"])

for name, info in expected.items():
    dist = meta.distribution(name)
    actual_version = Version(dist.version)
    expected_version = Version(info["version"])
    assert actual_version == expected_version, (
        f"{name}: installed {actual_version} != built {expected_version}"
    )
    raw_origin = dist.read_text("direct_url.json")
    assert raw_origin is not None, f"{name}: missing direct_url.json"
    origin = json.loads(raw_origin)
    assert "dir_info" not in origin, f"{name}: installed from directory instead of wheel"
    parsed = urlparse(origin["url"])
    assert parsed.scheme == "file", f"{name}: non-file origin {origin['url']}"
    installed_wheel = Path(url2pathname(parsed.path)).resolve()
    expected_wheel = Path(info["wheel"]).resolve()
    assert installed_wheel == expected_wheel, (
        f"{name}: origin {installed_wheel} != built {expected_wheel}"
    )

provider_dists = {
    canonicalize_name(ep.dist.name)
    for ep in meta.entry_points(group="medmlx.models")
    if ep.dist is not None
}
unexpected = sorted(provider_dists - {"medmlx"} - allowed_providers)
assert not unexpected, f"Unexpected model providers installed: {unexpected}"
missing = sorted(allowed_providers - provider_dists)
assert not missing, f"Candidate wheels without medmlx.models entry points: {missing}"

if "nnunet-mlx" in allowed_providers:
    source = Path(payload["provider_dirs"]["nnunet-mlx"])
    catalog = meta.distribution("medmlx").locate_file("medmlx/_nnunet.json")
    subprocess.run(
        [sys.executable, "-I", source / "scripts/export_checkpoints.py", catalog, "--check"],
        check=True,
    )
"""


@dataclass(frozen=True)
class _BuiltWheel:
    name: str
    version: str
    wheel: Path


def _read_project_meta(project_dir: Path) -> tuple[str, str | None, bool]:
    """Read distribution name, optional static version and workspace status from pyproject.toml."""
    pyproject = project_dir / "pyproject.toml"
    raw = cast(dict[str, object], tomllib.loads(pyproject.read_text(encoding="utf-8")))
    project_obj = raw.get("project")
    if not isinstance(project_obj, dict):
        raise ValueError(f"Missing [project] table in {pyproject}")
    project = cast(dict[str, object], project_obj)
    name_obj = project.get("name")
    if not isinstance(name_obj, str) or not name_obj:
        raise ValueError(f"Missing project.name in {pyproject}")
    version_obj = project.get("version")
    version = version_obj if isinstance(version_obj, str) and version_obj else None
    tool_obj = raw.get("tool")
    is_workspace = False
    if isinstance(tool_obj, dict):
        uv_obj = cast(dict[str, object], tool_obj).get("uv")
        is_workspace = isinstance(uv_obj, dict) and "workspace" in cast(dict[str, object], uv_obj)
    return name_obj, version, is_workspace


def _resolve_provider_dir(entry: str, sibling_root: Path) -> Path:
    """Resolve a sibling provider repository name or explicit checkout path."""
    candidate = Path(entry)
    resolved = (
        candidate.resolve()
        if candidate.is_absolute() or "/" in entry or "\\" in entry
        else (sibling_root / candidate).resolve()
    )
    if not (resolved / "pyproject.toml").is_file():
        raise ValueError(f"Missing pyproject.toml in provider directory: {resolved}")
    return resolved


def _build_wheel(
    project_dir: Path,
    wheel_dir: Path,
    *,
    package: str | None = None,
) -> _BuiltWheel:
    """Build one wheel into wheel_dir and verify its filename matches pyproject metadata."""
    meta_dir = project_dir / "packages/core" if package == "medmlx-core" else project_dir
    declared_name, declared_version, is_workspace = _read_project_meta(meta_dir)
    if package is None and is_workspace:
        package = declared_name
    before = set(wheel_dir.glob("*.whl"))
    command: list[str | Path] = ["uv", "build", "--wheel", "--out-dir", wheel_dir]
    if package is not None:
        command.extend(["--package", package])
    subprocess.run(command, cwd=project_dir, check=True)
    added = sorted(set(wheel_dir.glob("*.whl")) - before)
    if len(added) != 1:
        raise RuntimeError(
            f"Expected 1 built wheel for {declared_name}, got {len(added)}: {added}"
        )
    wheel = added[0].resolve()
    wheel_name, wheel_version, _, _ = parse_wheel_filename(wheel.name)
    expected_name = canonicalize_name(declared_name)
    if wheel_name != expected_name:
        raise RuntimeError(f"Built wheel {wheel.name} did not match package {declared_name}")
    if declared_version is not None and wheel_version != Version(declared_version):
        raise RuntimeError(
            f"Built wheel {wheel.name} version {wheel_version} != pyproject {declared_version}"
        )
    return _BuiltWheel(name=expected_name, version=str(wheel_version), wheel=wheel)


def _run_published_or_local_core(work: Path, python: Path, *, local_core: bool) -> None:
    """Test the built hub against the minimum published core or the local core wheel."""
    raw = cast(dict[str, object], tomllib.loads((ROOT / "pyproject.toml").read_text()))
    project = cast(dict[str, object], raw["project"])
    deps = [Requirement(item) for item in cast(list[str], project["dependencies"])]
    core = next(dep for dep in deps if dep.name == "medmlx-core")
    minimum = next(limit.version for limit in core.specifier if limit.operator == ">=")
    wheel_dir = work / "wheels"
    packages = ["medmlx", "medmlx-core"] if local_core else ["medmlx"]
    for package in packages:
        subprocess.run(
            ["uv", "build", "--wheel", "--package", package, "--out-dir", wheel_dir],
            cwd=ROOT,
            check=True,
        )
    hub, = wheel_dir.glob("medmlx-*.whl")
    core_requirement = f"medmlx-core=={minimum}"
    if local_core:
        candidate, = wheel_dir.glob("medmlx_core-*.whl")
        core_requirement = candidate.as_uri()
    subprocess.run(
        [
            "uv", "pip", "install", "--python", python, *_TEST_PACKAGES,
            f"medmlx[all,mcp] @ {hub.as_uri()}", core_requirement,
        ],
        cwd=work,
        check=True,
    )
    subprocess.run(["uv", "pip", "check", "--python", python], cwd=work, check=True)
    # Use an isolated interpreter and the wheel's distribution metadata even in workers.
    subprocess.run(
        [python, "-I", "-m", "pytest", "-q", "-rs", *_WHEEL_TESTS],
        cwd=work,
        check=True,
    )


def _run_local_candidates(work: Path, python: Path, provider_dirs: Sequence[Path]) -> None:
    """Build hub, core and local provider wheels and verify them offline after setup."""
    wheel_dir = work / "wheels"
    wheel_dir.mkdir(parents=True, exist_ok=True)
    hub = _build_wheel(ROOT, wheel_dir, package="medmlx")
    core = _build_wheel(ROOT, wheel_dir, package="medmlx-core")
    providers = [_build_wheel(provider_dir, wheel_dir) for provider_dir in provider_dirs]

    # A full candidate set must solve the same extras as the public install.
    # For a targeted run, avoid filling in other providers from PyPI.
    index = ROOT / "src/medmlx/_providers.json"
    names = cast(dict[str, list[str]], json.loads(index.read_text(encoding="utf-8")))
    complete = {canonicalize_name(name) for name in names} <= {item.name for item in providers}
    extras = "all,mcp" if complete else "dicom,mcp"
    subprocess.run(
        [
            "uv", "pip", "install", "--python", python, *_TEST_PACKAGES,
            "pillow", "scipy", "pydantic", f"medmlx[{extras}] @ {hub.wheel.as_uri()}",
            f"medmlx-core @ {core.wheel.as_uri()}",
            *(f"{item.name} @ {item.wheel.as_uri()}" for item in providers),
        ],
        cwd=work,
        check=True,
    )

    offline_env = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "UV_OFFLINE": "1",
    }
    # A requested provider-case gate must not silently become a skipped test.
    if manifest := offline_env.get("MEDMLX_PROVIDER_CASES"):
        offline_env["MEDMLX_PROVIDER_CASES"] = str(Path(manifest).expanduser().resolve())

    verification = {
        "expected": {
            item.name: {"version": item.version, "wheel": str(item.wheel)}
            for item in (hub, core, *providers)
        },
        "provider_dirs": {
            item.name: str(path) for item, path in zip(providers, provider_dirs, strict=True)
        },
    }
    subprocess.run(
        [python, "-I", "-c", _VERIFY_CANDIDATES_SCRIPT, json.dumps(verification)],
        cwd=work,
        env=offline_env,
        check=True,
    )
    subprocess.run(
        ["uv", "pip", "check", "--python", python],
        cwd=work,
        env=offline_env,
        check=True,
    )
    tests = _WHEEL_TESTS + _FULL_WORKFLOW_TESTS if complete else _WHEEL_TESTS
    subprocess.run(
        [python, "-I", "-m", "pytest", "-q", "-rs", *tests],
        cwd=work,
        env={**offline_env, "MEDMLX_CHECK_DECLARATIONS": "1"},
        check=True,
    )


def main() -> None:
    """Use a clean environment so workspace sources cannot hide a broken minimum."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--local-core", action="store_true", help="Build the core wheel too")
    mode.add_argument(
        "--local-providers",
        nargs="*",
        metavar="SIBLING",
        help=(
            "Build hub, core, and sibling provider wheels into a minimal clean venv "
            "and verify offline. Defaults to every indexed provider with medmlx[all,mcp]."
        ),
    )
    options = parser.parse_args()
    local_core = bool(options.local_core)
    raw_providers = options.local_providers
    local_providers = (
        [str(item) for item in cast(list[object], raw_providers)]
        if isinstance(raw_providers, list)
        else []
    )
    if raw_providers == []:
        index = ROOT / "src/medmlx/_providers.json"
        names = cast(dict[str, list[str]], json.loads(index.read_text(encoding="utf-8")))
        if not names:
            parser.error("The provider index is empty")
        local_providers = ["mlx-radiomics" if name == "mlxradiomics" else name for name in names]
    provider_dirs: list[Path] = []
    if local_providers:
        seen = {"medmlx", "medmlx-core"}
        for entry in local_providers:
            try:
                provider_dir = _resolve_provider_dir(entry, ROOT.parent)
                name, _, _ = _read_project_meta(provider_dir)
            except ValueError as error:
                parser.error(str(error))
            canonical = canonicalize_name(name)
            if canonical in seen:
                parser.error(f"Duplicate or reserved candidate package: {name}")
            seen.add(canonical)
            provider_dirs.append(provider_dir)

    with TemporaryDirectory(prefix="medmlx-wheels-") as scratch:
        work = Path(scratch).resolve()
        python = work / "env/bin/python"
        subprocess.run(
            ["uv", "venv", "--python", sys.executable, python.parent.parent],
            cwd=work,
            check=True,
        )
        if provider_dirs:
            _run_local_candidates(work, python, provider_dirs)
        else:
            _run_published_or_local_core(work, python, local_core=local_core)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as failure:
        # The failing command has already printed its diagnostic to the terminal.
        sys.exit(failure.returncode)

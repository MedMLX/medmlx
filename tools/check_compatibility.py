"""Exercise the built hub with published dependencies or a local core candidate."""

from __future__ import annotations

import argparse
import subprocess
import sys
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Use a clean environment so workspace sources cannot hide a broken minimum."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-core", action="store_true", help="Build the core wheel too")
    options = parser.parse_args()
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    deps = [Requirement(item) for item in project["dependencies"]]
    core = next(dep for dep in deps if dep.name == "medmlx-core")
    minimum = next(limit.version for limit in core.specifier if limit.operator == ">=")
    with TemporaryDirectory(prefix="medmlx-wheels-") as scratch:
        work = Path(scratch)
        wheel_dir = work / "wheels"
        python = work / "env/bin/python"
        subprocess.run(["uv", "venv", "--python", sys.executable, python.parent.parent],
                       cwd=work, check=True)
        packages = ["medmlx", "medmlx-core"] if options.local_core else ["medmlx"]
        for package in packages:
            subprocess.run(["uv", "build", "--wheel", "--package", package, "--out-dir", wheel_dir],
                           cwd=ROOT, check=True)
        hub, = wheel_dir.glob("medmlx-*.whl")
        core_requirement = f"medmlx-core=={minimum}"
        if options.local_core:
            candidate, = wheel_dir.glob("medmlx_core-*.whl")
            core_requirement = candidate.as_uri()
        subprocess.run([
            "uv", "pip", "install", "--python", python, "pytest", "hypothesis",
            f"medmlx[all,mcp] @ {hub.as_uri()}", core_requirement,
        ], cwd=work, check=True)
        subprocess.run(["uv", "pip", "check", "--python", python], cwd=work, check=True)
        # Use an isolated interpreter and the wheel's distribution metadata even in workers.
        subprocess.run([
            python, "-I", "-m", "pytest", "-q", ROOT / "tests/test_dicom_run.py",
            ROOT / "tests/test_providers.py",
        ], cwd=work, check=True)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as failure:
        # The failing command has already printed its diagnostic to the terminal.
        sys.exit(failure.returncode)

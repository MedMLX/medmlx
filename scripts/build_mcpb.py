"""Build the Claude Desktop extension (dist/medmlx.mcpb) for a released version.

Run after the matching MedMLX version is available on PyPI, because the bundle
installs it from there::

    uv run python scripts/build_mcpb.py

The bundle uses the MCPB ``uv`` server type so Claude Desktop provisions Python
and locked dependencies without manual terminal setup.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from medmlx import __version__

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "mcpb"
MCPB_CLI = "@anthropic-ai/mcpb@2.1.2"


def stamp_version(bundle: Path, version: str) -> None:
    """Set the extension and pinned MedMLX versions inside a staged bundle directory."""
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["version"] = version
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    pyproject_path = bundle / "pyproject.toml"
    text = pyproject_path.read_text(encoding="utf-8")
    text, versions = re.subn(
        r'^version = "[^"]+"$', f'version = "{version}"', text, flags=re.MULTILINE,
    )
    text, pins = re.subn(
        r'"medmlx(\[[^\]]+\])?==[^"]+"', rf'"medmlx\1=={version}"', text,
    )
    if versions != 1 or pins != 1:
        raise SystemExit("mcpb/pyproject.toml must contain one version and one medmlx pin")
    pyproject_path.write_text(text, encoding="utf-8")


def main() -> None:
    """Lock dependencies, validate manifest, and pack ``dist/medmlx.mcpb``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "dist" / "medmlx.mcpb",
        help="bundle output path (default: dist/medmlx.mcpb)",
    )
    args = parser.parse_args()
    output = Path(str(args.output)).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix="medmlx-mcpb-") as staging:
        bundle = Path(staging) / "medmlx"
        shutil.copytree(
            SOURCE,
            bundle,
            ignore=shutil.ignore_patterns(".venv", "__pycache__", "*.pyc", "uv.lock"),
        )
        stamp_version(bundle, __version__)
        subprocess.run(["uv", "lock", "--directory", str(bundle)], check=True)
        subprocess.run(
            ["npx", "-y", MCPB_CLI, "validate", str(bundle / "manifest.json")],
            check=True,
        )
        subprocess.run(
            ["npx", "-y", MCPB_CLI, "pack", str(bundle), str(output)],
            check=True,
        )

    print(
        json.dumps(
            {
                "bundle": str(output),
                "version": __version__,
                "bytes": output.stat().st_size,
            }
        )
    )


if __name__ == "__main__":
    main()

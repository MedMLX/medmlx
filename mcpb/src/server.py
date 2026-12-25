"""Start the MedMLX MCP server for Claude Desktop.

The manifest passes ``--root`` with the user's work folder; ``uv run --directory``
makes the extension folder the working directory, so ``serve``'s default root
would otherwise point inside the bundle.
"""

import sys

from medmlx.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["serve", *sys.argv[1:]]))

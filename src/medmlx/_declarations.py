"""Load installed model declarations without importing providers in the supervisor."""

import json
import sys
from contextlib import redirect_stdout

from medmlx.registry import load_declarations


def main() -> None:
    """Match the caller's distribution search path and keep provider prints off the wire."""
    paths, entries = json.load(sys.stdin)
    sys.path[:] = paths
    with redirect_stdout(sys.stderr):
        payload = load_declarations(entries)
    sys.stdout.write(payload)


if __name__ == "__main__":
    main()

"""Stream completed declarations so a stalled import cannot hide its siblings."""

import json
import sys
from contextlib import redirect_stdout

from medmlx.registry import load_declaration


def main() -> None:
    """Keep provider prints off the wire and flush before starting each new import."""
    paths, entries = json.load(sys.stdin)
    sys.path[:] = paths
    wire = sys.stdout
    with redirect_stdout(sys.stderr):
        for entry in entries:
            print(load_declaration(*entry), file=wire, flush=True)


if __name__ == "__main__":
    main()

"""gdown 5.x download helper used by the RadImageNet recipe."""

from os import PathLike
from typing import Protocol

class _SupportsWrite(Protocol):
    def write(self, chunk: bytes) -> int: ...

def download(
    url: str | None = None,
    output: str | PathLike[str] | _SupportsWrite | None = None,
    quiet: bool = False,
    *,
    use_cookies: bool = True,
    verify: bool = True,
    id: str | None = None,
) -> str | None: ...

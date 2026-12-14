"""Hugging Face Hub download helpers used by medmlx-convert."""

def hf_hub_download(
    repo_id: str,
    filename: str,
    *,
    revision: str | None = None,
    local_files_only: bool = False,
) -> str: ...

def snapshot_download(
    repo_id: str,
    *,
    revision: str | None = None,
    allow_patterns: list[str] | str | None = None,
    local_files_only: bool = False,
) -> str: ...

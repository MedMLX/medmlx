"""MedGemma 2 single-image report generation through the isolated Gemma 4 runtime."""

from __future__ import annotations

from typing import TYPE_CHECKING

from medmlx.adapters.medvlm import check_runtime, run_report

if TYPE_CHECKING:
    from medmlx_core import ModelDeclaration

MODEL: ModelDeclaration = {
    "id": "medgemma-2", "label": "MedGemma 2", "task": "report-generation",
    "run": "medmlx.adapters.medgemma2:run",
    "readiness": "medmlx.adapters.medgemma2:readiness",
    "summary": "Generate text from a PNG or JPEG with MedGemma 2 E4B or 26B-A4B.",
    "setup_supported": False,
}


def readiness() -> dict[str, object]:
    return check_runtime("medgemma-2")


def run(
    *, image_path: str, prompt: str, output_dir: str, weights_path: str,
    max_new_tokens: int = 2000, timeout_seconds: float = 300, overwrite: bool = False,
) -> dict[str, object]:
    """Generate a report from one local PNG or JPEG and a MedGemma 2 checkpoint.

    Args:
        image_path: Local PNG or JPEG.
        prompt: Question or instruction for the image, up to 16384 characters.
        output_dir: Folder for report.json with the generated text and token counts.
        weights_path: Local E4B or 26B-A4B MLX safetensors checkpoint folder.
        max_new_tokens: Maximum generated tokens, from 1 to 2048.
        timeout_seconds: Seconds allowed for model loading and generation, from 1 to 3600.
        overwrite: Replace an existing report on successful generation.
    """
    return run_report(
        "medgemma-2", weights_path, image_path, prompt, output_dir,
        max_new_tokens, timeout_seconds, overwrite,
    )

"""Species, registration capabilities and replacements missing from provider declarations."""

from __future__ import annotations

DEFAULT_SPECIES = "human"

#: Superseded model IDs mapped to their newer recommended replacement.
SUPERSEDED_MODELS: dict[str, str] = {
    "nnunet-kits2019": "nnunet-kits2023",
    "nnunet-kits2021": "nnunet-kits2023",
    "nnunet-toothfairy2": "nnunet-toothfairy3",
    "nnunet-verse2019": "nnunet-verse2020",
    "siam": "siam-v4",
}

#: Non-human species overrides for runtimes that have not yet declared ``species``.
MODEL_SPECIES: dict[str, str] = {
    "nnunet-mouse-tumor-ct": "mouse",
}

#: Registration capabilities when installed declarations omit multimodal details.
CROSS_MODAL_REGISTRATION_MODELS: frozenset[str] = frozenset({"multigradicon"})
SINGLE_MODAL_REGISTRATION_MODELS: frozenset[str] = frozenset({"unigradicon"})

#: Workflows that compare two scans of a patient using any segmentation model.
COMPARISON_MODELS: frozenset[str] = frozenset({"compare-scans"})


def default_species(model_id: str, declared: str | None = None) -> str:
    """Return normalized declared species, curated species override, or ``human``."""
    if declared is not None:
        return declared.strip().lower()
    return MODEL_SPECIES.get(model_id, DEFAULT_SPECIES)


def default_superseded_by(model_id: str, declared: str | None = None) -> str | None:
    """Return declared replacement model ID or curated replacement when superseded."""
    if declared is not None:
        return declared
    return SUPERSEDED_MODELS.get(model_id)


__all__ = [
    "COMPARISON_MODELS",
    "CROSS_MODAL_REGISTRATION_MODELS",
    "DEFAULT_SPECIES",
    "MODEL_SPECIES",
    "SINGLE_MODAL_REGISTRATION_MODELS",
    "SUPERSEDED_MODELS",
    "default_species",
    "default_superseded_by",
]

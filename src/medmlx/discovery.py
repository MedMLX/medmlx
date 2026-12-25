"""Search installed providers, rank recommendations and plan inputs."""

from __future__ import annotations

import inspect
import re
from pathlib import Path

from medmlx_core.declarations import ImageInput, InputOption
from packaging.utils import canonicalize_name

from medmlx import catalog, curation, families, inputs, memory, registry
from medmlx.curation import ModelTier
from medmlx.dicom_cohort import plan as plan_dicom_cohort
from medmlx.payloads import (
    CheckpointListPayload,
    CohortPlan,
    DicomSeries,
    ModelDescription,
    ModelListItem,
    ModelListPayload,
    ModelRecommendation,
    PackageListPayload,
    RecommendationPayload,
    UnmatchedInputs,
)
from medmlx.validation import weights_check


def _canonical(name: str | None) -> str:
    return "" if name is None else canonicalize_name(name)


def _runtime_package(spec: registry.ModelSpec) -> str:
    """Attribute models to their declaring distribution."""
    return _canonical(spec.package)


def list_packages() -> PackageListPayload:
    """Describe the optional runtime families, what is installed and what each declares.

    ``families`` lists the ``segment``, ``generate``, ``vision`` and ``vlm`` extras. Each
    carries the installed ``medmlx`` version and one row per runtime requirement:
    its name, its source (a Git URL or a version specifier), its installed
    version (``None`` when absent) and the sorted ids of the models it declares.
    ``other_models`` lists discovered models whose runtime is not a member of any
    family. ``discovery_errors`` reports entry points that could not be used, and
    ``discovery_warnings`` the declaration fields this version ignores.
    """
    tree = families.families()
    discovery = registry.discover()
    declared: dict[str, list[str]] = {}
    for spec in discovery.models.values():
        declared.setdefault(_runtime_package(spec), []).append(spec.id)
    members = families.family_index(tree)
    return {
        "families": [
            {
                "name": family.name,
                "version": family.version,
                "packages": [
                    {
                        "name": package.name,
                        "version": package.version,
                        "source": package.source,
                        "models": sorted(declared.get(_canonical(package.name), [])),
                    }
                    for package in family.packages
                ],
            }
            for family in tree
        ],
        "other_models": sorted(
            spec.id for spec in discovery.models.values() if _runtime_package(spec) not in members
        ),
        "discovery_errors": discovery.errors,
        "discovery_warnings": discovery.warnings,
    }


_SYNONYM_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"xray", "cxr", "radiograph", "radiographs"}),
    frozenset({"renal", "kidney", "kidneys"}),
    frozenset({"hepatic", "liver"}),
    frozenset({"cardiac", "heart"}),
    frozenset({"brain", "cerebral"}),
    frozenset({"interactive", "promptable", "prompted", "prompt", "prompts"}),
    frozenset({"pulmonary", "lung", "lungs"}),
    frozenset({"tumor", "tumors", "tumour", "tumours", "lesion", "lesions"}),
    frozenset({"nodule", "nodules"}),
    frozenset({"rib", "ribs"}),
    frozenset({"muscle", "muscles"}),
    frozenset({"report", "reports", "reporting"}),
    frozenset({"register", "registration", "align", "alignment"}),
    frozenset({"vessel", "vessels", "vascular"}),
    frozenset({"cyst", "cysts"}),
    frozenset({"bleed", "hemorrhage", "haemorrhage"}),
    frozenset({"stroke", "ischemic", "infarct", "infarction"}),
    frozenset({"spine", "spinal", "vertebra", "vertebrae"}),
    frozenset({"prostate", "prostatic"}),
    frozenset({"pancreas", "pancreatic"}),
    frozenset({"mri", "mr"}),
    frozenset({"histopathology", "pathology", "wsi"}),
    frozenset({"endoscopy", "endoscopic"}),
)
_SYNONYMS: dict[str, frozenset[str]] = {
    word: group for group in _SYNONYM_GROUPS for word in group
}
_PHRASE_SYNONYMS: dict[str, tuple[frozenset[str], ...]] = {
    "hcc": (
        frozenset({"hcc"}),
        frozenset({"hepatocellular"}),
        frozenset({"liver", "tumor"}),
        frozenset({"liver", "lesion"}),
    ),
    "pdac": (
        frozenset({"pdac"}),
        frozenset({"pancreas", "cancer"}),
        frozenset({"pancreatic", "cancer"}),
        frozenset({"pancreas", "tumor"}),
    ),
    "gbm": (frozenset({"gbm"}), frozenset({"glioblastoma"})),
    "nsclc": (frozenset({"nsclc"}), frozenset({"lung", "cancer"}), frozenset({"lung", "tumor"})),
}
_GENERATION_INTENT = frozenset({
    "generate", "generation", "synthetic", "synthesis", "simulate", "simulated", "diffusion",
})
_TASK_HINTS: dict[str, str] = {
    "segment": "segmentation",
    "segmentation": "segmentation",
    "mask": "segmentation",
    "parcellation": "segmentation",
    "register": "correspondence",
    "registration": "correspondence",
    "align": "correspondence",
    "alignment": "correspondence",
    "detect": "detection",
    "detection": "detection",
    "report": "report-generation",
    "reports": "report-generation",
    "findings": "report-generation",
    "radiomics": "feature-extraction",
    "feature": "feature-extraction",
    "features": "feature-extraction",
    "embedding": "feature-extraction",
    "embeddings": "feature-extraction",
    "generate": "generation",
    "generation": "generation",
    "synthetic": "generation",
    "synthesis": "generation",
    "simulate": "generation",
    "simulated": "generation",
}
_GOAL_STOPWORDS = frozenset({
    "a", "an", "and", "best", "clinical", "find", "for", "from", "i", "image", "images", "in",
    "into", "me", "model", "models", "my", "need", "of", "on", "or", "run", "scan", "scans",
    "show", "that", "the", "to", "two", "use", "volume", "volumes", "want", "which", "whole",
    "with", "3d", "2d",
})
_REGION_MODIFIERS = frozenset({
    "abdomen", "abdominal", "body", "chest", "head", "neck", "pelvic", "pelvis", "thoracic",
    "torso",
})
_ABDOMINAL_ANATOMY_MARKERS = frozenset({
    "liver", "spleen", "kidney", "pancreas", "stomach", "colon", "duodenum", "gallbladder",
})
_VISCERAL_ORGAN_MARKERS = _ABDOMINAL_ANATOMY_MARKERS | frozenset({
    "heart", "lung", "aorta", "esophagus", "trachea", "bladder",
})
_SPECIES_HINTS: dict[str, str] = {
    "mouse": "mouse",
    "mice": "mouse",
    "murine": "mouse",
    "rat": "rat",
    "rats": "rat",
    "human": "human",
    "patient": "human",
    "patients": "human",
}
# Keep fdg as a PET metadata token without turning standalone "fdg" into a mandatory PET filter
# unless matched as modality, while mapping x-ray / alias forms uniformly.
_MODALITY_HINTS: dict[str, str] = {
    alias: canonical
    for alias, canonical in inputs.MODALITY_TO_CANONICAL.items()
    if alias != "fdg"
}
_SPECIALIST_MODALITY_TERMS = frozenset({
    word
    for canonical in ("radiograph", "pathology", "endoscopy", "ultrasound")
    for word in inputs.MODALITY_SYNONYMS[canonical]
})


def _has_modality(option: InputOption, modality: str | None) -> bool:
    """Whether an image of ``option`` has the canonical ``modality``; any option when None.

    Both sides are canonical, so a ``MR`` filter matches a declared ``MRI`` channel and
    ``xray`` matches ``X-ray``.
    """
    return modality is None or any(
        inputs.canonical_modality(image["modality"]) == modality
        for image in option["images"].values()
    )


def _words(text: str) -> set[str]:
    """Treat separators in provider names such as kidney_left as word boundaries."""
    normalized = re.sub(r"\bx[- ]ray\b", "xray", text.casefold())
    return set(re.findall(r"[^\W_]+", normalized))


def _search_terms(field: str, text: str | None) -> set[str]:
    if text is None:
        return set()
    terms = _words(text)
    if not terms:
        raise ValueError(f"{field} must contain at least one word")
    return terms


def _word_matches(words: set[str], token: str) -> bool:
    """Whether ``words`` contains ``token`` or any synonym in its equivalence group."""
    return bool(words & _SYNONYMS.get(token, frozenset({token})))


def _satisfies_token(words: set[str], token: str) -> bool:
    """Whether ``words`` satisfies ``token`` directly, by synonym, or via phrase expansion."""
    if _word_matches(words, token):
        return True
    phrases = _PHRASE_SYNONYMS.get(token)
    if phrases is None:
        return False
    return any(all(_word_matches(words, part) for part in phrase) for phrase in phrases)


def _matching_labels(
    spec: registry.ModelSpec, query: set[str], output_label: set[str],
) -> dict[str, str] | None:
    """Return matching labels, an empty mapping for a text-only hit, or None for a miss."""
    metadata = (spec.id, spec.label, spec.task, spec.package or "", spec.summary or "")
    meta_words = _words(" ".join(metadata))
    remaining = {token for token in query if not _satisfies_token(meta_words, token)}
    if output_label:
        # An exact label request for "left kidney" must exclude "kidney_cyst_left".
        if not all(_satisfies_token(output_label, token) for token in remaining):
            return None
        return {str(k): name for k, name in spec.labels if _words(name) == output_label} or None

    # A description can mention "liver tumor" without declaring a tumor label.
    # If the metadata alone matches, only report labels matching the full query.
    required = remaining or query
    matches = {
        str(k): name for k, name in spec.labels
        if all(_satisfies_token(_words(name), token) for token in required)
    }
    return matches if matches or not remaining else None


def _is_cached(spec: registry.ModelSpec) -> bool:
    """Whether automatic weights are cached locally (or the model needs no weights)."""
    if not spec.requires_weights:
        return True
    return weights_check(spec, None, Path.cwd())["source"] == "cache"


def _relevance_score(
    spec: registry.ModelSpec,
    matched_labels: dict[str, str],
    query: set[str],
    output_label: set[str],
) -> float:
    """Score search relevance so exact task and organ matches rank ahead of generators."""
    score = 0.0
    id_label_words = _words(f"{spec.id} {spec.label}")
    summary_words = _words(spec.summary or "")
    all_terms = query | output_label
    for token in all_terms:
        if token in id_label_words:
            score += 18.0
        elif _satisfies_token(id_label_words, token):
            score += 12.0
        elif token in summary_words:
            score += 8.0
        elif _satisfies_token(summary_words, token):
            score += 5.0
    if matched_labels:
        score += 22.0
        label_word_sets = [_words(name) for name in matched_labels.values()]
        if output_label and any(words == output_label for words in label_word_sets):
            score += 16.0
        elif query and any(words <= query or query <= words for words in label_word_sets):
            score += 10.0
        # Focused models (e.g. liver-tumor specialist) slightly outrank 100-class atlas models
        # when both match the requested organ/pathology.
        if 0 < len(spec.labels) <= 10:
            score += 4.0
    if query and all(_satisfies_token(id_label_words, token) for token in query):
        score += 20.0
    for token in query:
        hinted_task = _TASK_HINTS.get(token)
        if hinted_task is not None and spec.task == hinted_task:
            score += 25.0
    if spec.task == "generation" and not (query & _GENERATION_INTENT):
        score -= 35.0
    return score


def _input_filters(
    available_inputs: list[ImageInput] | None, dicom_series: list[DicomSeries] | None,
    modality: str | None,
) -> tuple[inputs.Studies | None, list[inputs.Facts] | None, str | None]:
    """Validate the input filters and return the studies, image inventory and modality."""
    if dicom_series is not None and available_inputs is not None:
        raise ValueError("Choose either dicom_series or available_inputs")
    groups = inputs.studies(dicom_series) if dicom_series is not None else None
    available = inputs.inventory(available_inputs)
    if modality is not None:
        if not modality.strip():
            raise ValueError("modality must be non-empty text")
        modality = inputs.canonical_modality(modality)
    return groups, available, modality


def list_models(

    task: str | None = None, family: str | None = None, *, query: str | None = None,
    output_label: str | None = None, cohort: bool | None = None,
    modality: str | None = None, available_inputs: list[ImageInput] | None = None,
    dicom_series: list[DicomSeries] | None = None,
    fits_memory: bool | None = None, cached: bool | None = None,
    trainable: bool | None = None, tier: ModelTier | None = None,
) -> ModelListPayload:
    """List installed model declarations and every failed declaration.

    Args:
        task: Keep only models whose declared ``task`` equals this string.
        family: Keep only models whose runtime belongs to this extra, one of
            ``families.FAMILIES``. Models outside every family have ``family`` of
            ``None`` and never match a family filter.
        query: Match all words (with clinical synonym expansion) across ID, title,
            task, package, summary and at most one declared output label. Word order,
            case and separators are ignored.
        output_label: Require the same set of words as one complete declared label.
        cohort: True selects models with a cohort loader, False those without one.
        modality: Require this modality in an input option, including multi-image options.
            Aliases match, so ``MR`` selects ``MRI`` inputs and ``xray`` selects ``X-ray``.
        available_inputs: One description per available image. Each declared channel
            needs a distinct image with all the declared facts. Extra images are allowed.
            This compares metadata only. The runner checks the actual files and grid.
        dicom_series: Rows from ``list_dicom_series`` in place of ``available_inputs``.
            Each option must match within one study. Returned ``dicom_matches`` give
            candidate series and proposed input arguments. No files are converted.
        fits_memory: True keeps models whose effective peak fits available memory;
            False keeps models whose effective peak exceeds available memory.
        cached: True keeps models whose automatic weights are cached locally (or
            that require no weights); False keeps models without cached weights.
        trainable: True keeps models declaring a trainer; False keeps non-trainable ones.
        tier: Keep only models whose declared tier equals this value.

    Returns:
        ``models`` contains one row per matching declaration in ID order, ranked by relevance when
        ``query`` or ``output_label`` is provided. Text searches include ``matched_labels``
        keyed by label value, empty for a metadata-only match.
        Input filters return only matching options. Models without declared image
        requirements appear only when neither input filter is set. With a query
        or output label, ``unmatched_inputs`` lists unmet alternatives by study.
        Discovery errors and warnings are always returned unfiltered.

    Raises:
        ValueError: ``family`` is not a known family, a text filter has no words, or
            both ``available_inputs`` and ``dicom_series`` are provided.
    """
    terms = _search_terms("query", query)
    label_terms = _search_terms("output_label", output_label)
    if family is not None and family not in families.FAMILIES:
        raise ValueError(
            f"Unknown family {family!r}; choose one of {', '.join(families.FAMILIES)}"
        )
    groups, available, modality = _input_filters(available_inputs, dicom_series, modality)
    discovery = registry.discover()
    members = families.family_index(families.families())
    mem_snapshot = memory.ReadinessMemory() if fits_memory is not None else None
    scored_rows: list[tuple[float, str, ModelListItem]] = []
    unmatched: list[UnmatchedInputs] = []
    for spec in discovery.models.values():
        if task is not None and spec.task != task:
            continue
        if tier is not None and spec.tier != tier:
            continue
        if cohort is not None and (spec.cohort is not None) != cohort:
            continue
        if trainable is not None and (spec.train is not None) != trainable:
            continue
        if cached is not None and _is_cached(spec) != cached:
            continue
        if mem_snapshot is not None:
            fit = mem_snapshot.check(spec.id, spec.version, spec.peak_memory_gb)["fits"]
            if fit is not fits_memory:
                continue
        member = members.get(_runtime_package(spec))
        if family is not None and member != family:
            continue
        row: ModelListItem = {**spec.to_payload(), "family": member}
        matched: dict[str, str] = {}
        if terms or label_terms:
            labels = _matching_labels(spec, terms, label_terms)
            if labels is None:
                continue
            matched = labels
            row["matched_labels"] = labels
        if modality is not None or available is not None or groups is not None:
            options = [option for option in row.get("input_requirements", [])
                       if _has_modality(option, modality)]
            if not options:
                continue
            explain = bool(terms or label_terms)
            if groups is not None:
                accepted, plans = inputs.dicom_matches(options, groups, model_id=spec.id)
                if explain:
                    matched_uids = {plan["study_uid"] for plan in plans}
                    for uid, entries in groups.items():
                        if uid not in matched_uids:
                            unmatched.append(inputs.unmet(
                                spec.id, options, uid, [facts for _, facts in entries],
                            ))
                options, row["dicom_matches"] = accepted, plans
            elif available is not None:
                accepted = [option for option in options if inputs.matches(option, available)]
                if explain and not accepted:
                    unmatched.append(inputs.unmet(spec.id, options, None, available))
                options = accepted
            if not options:
                continue
            row["input_requirements"] = options
        score = _relevance_score(spec, matched, terms, label_terms) if (terms or label_terms) else 0
        scored_rows.append((score, spec.id, row))
    scored_rows.sort(key=lambda item: (-item[0], item[1]))
    rows = [item[2] for item in scored_rows]
    result: ModelListPayload = {
        "models": rows,
        "discovery_errors": discovery.errors,
        "discovery_warnings": discovery.warnings,
    }
    if dicom_series is not None:
        result["dicom_series"] = dicom_series
    if unmatched:
        result["unmatched_inputs"] = unmatched
    return result


def recommend_models(
    goal: str,
    *,
    modality: str | None = None,
    available_inputs: list[ImageInput] | None = None,
    dicom_series: list[DicomSeries] | None = None,
    task: str | None = None,
    species: str | None = None,
    fits_memory: bool = False,
    cached_only: bool = False,
    limit: int = 5,
) -> RecommendationPayload:
    """Rank installed models for a clinical imaging goal using synonyms, inputs and memory.

    Args:
        goal: Plain-English clinical description, such as ``"segment HCC on abdominal CT"``.
            A goal naming several modalities ("CT or MRI") keeps models for any of them
            and scores those covering every named modality higher; registration needs
            all named modalities in one input alternative.
        modality: Optional required input modality (e.g. ``"CT"``, ``"MRI"``); aliases
            such as ``"MR"`` match as in ``list_models``.
        available_inputs: Optional available scans to filter compatible input requirements.
        dicom_series: Optional rows from ``list_dicom_series`` to match by study.
        task: Optional required model task.
        species: Keep only models for this species. By default the species the goal
            names (mouse, rat or human), otherwise human.
        fits_memory: When True, exclude models whose peak exceeds available memory.
        cached_only: When True, include only locally cached (or weight-free) models.
        limit: Maximum number of top recommendations to return (1 to 25).

    Raises:
        ValueError: ``goal`` has no words, ``limit`` is out of bounds, or both
            ``available_inputs`` and ``dicom_series`` are provided.
    """
    goal_words = _search_terms("goal", goal)
    if type(limit) is not int or not 1 <= limit <= 25:
        raise ValueError("limit must be an integer between 1 and 25")
    groups, available, modality = _input_filters(available_inputs, dicom_series, modality)

    # Separate clinical content terms from natural-language filler words.
    # Keep radiograph/xray/cxr in clinical terms because radiograph models declare no CT/MRI reqs.
    hinted_tasks = {_TASK_HINTS[w] for w in goal_words if w in _TASK_HINTS}
    # A generated report is text, and a mask can be an input to feature extraction.
    if "report-generation" in hinted_tasks:
        hinted_tasks.discard("generation")
    if "radiomics" in goal_words and not goal_words & {"segment", "segmentation"}:
        hinted_tasks.discard("segmentation")
    # General registration models can align scans without naming the anatomy in their labels.
    registration = hinted_tasks == {"correspondence"}
    hinted_modalities = {_MODALITY_HINTS[w] for w in goal_words if w in _MODALITY_HINTS}
    clinical_terms = {
        w for w in goal_words
        if w not in _GOAL_STOPWORDS
        and (w not in _TASK_HINTS or w in {"report", "reports", "radiomics"})
        and (w not in _MODALITY_HINTS or w in _SPECIALIST_MODALITY_TERMS)
    }
    if {"radiomics", "mask"} <= goal_words:
        clinical_terms.add("mask")
    search_terms = (
        clinical_terms or {w for w in goal_words if w not in _GOAL_STOPWORDS} or goal_words
    )

    def _term_weight(term: str) -> float:
        if term in _PHRASE_SYNONYMS:
            return 2.0
        if term in _SPECIALIST_MODALITY_TERMS:
            return 1.8
        if term in _REGION_MODIFIERS:
            return 0.4
        return 1.0

    total_term_weight = sum(_term_weight(t) for t in search_terms) or 1.0

    discovery = registry.discover()
    members = families.family_index(families.families())
    mem_snapshot = memory.ReadinessMemory()
    avail_bytes = memory.available_bytes()
    available_gb = None if avail_bytes is None else round(avail_bytes / 1e9, 1)

    if species is not None:
        norm_species = species.strip().lower()
        if not norm_species:
            raise ValueError("species must be non-empty text")
        target_species = {norm_species}
    else:
        target_species = {
            _SPECIES_HINTS[w] for w in goal_words if w in _SPECIES_HINTS
        } or {"human"}
    want_generation = "generation" in hinted_tasks or bool(goal_words & _GENERATION_INTENT)

    ranked: list[tuple[float, str, ModelRecommendation]] = []
    for spec in discovery.models.values():
        if task is not None and spec.task != task:
            continue
        if task is None and spec.task == "generation" and not want_generation:
            continue
        if spec.effective_species() not in target_species:
            continue
        if (
            task is None and hinted_tasks and spec.task not in hinted_tasks
            and (registration or not clinical_terms)
        ):
            continue
        is_cached = _is_cached(spec)
        if cached_only and not is_cached:
            continue
        mem_check = mem_snapshot.check(spec.id, spec.version, spec.peak_memory_gb)
        model_fits = mem_check["fits"]
        if fits_memory and model_fits is False:
            continue

        options = spec.to_payload().get("input_requirements", [])
        dicom_plans = None
        if modality is not None or available is not None or groups is not None:
            options = [option for option in options if _has_modality(option, modality)]
            if not options:
                continue
            if groups is not None:
                options, dicom_plans = inputs.dicom_matches(options, groups, model_id=spec.id)
                if not options:
                    continue
            elif available is not None:
                options = [option for option in options if inputs.matches(option, available)]
                if not options:
                    continue

        meta_words_raw = _words(
            f"{spec.id} {spec.label} {spec.task} {spec.package or ''} {spec.summary or ''}"
        )
        covered_modalities: set[str] = set()
        if hinted_modalities:
            if options:
                option_modalities = [
                    {
                        inputs.canonical_modality(img["modality"])
                        for img in opt["images"].values()
                    }
                    for opt in options
                ]
                if registration:
                    # CT-to-MRI registration needs both modalities in one alternative.
                    if not any(hinted_modalities <= mods for mods in option_modalities):
                        continue
                    covered_modalities = set(hinted_modalities)
                else:
                    # Separate CT and MRI alternatives serve "CT or MRI". A model for one
                    # named modality stays a candidate and scores below full coverage.
                    covered_modalities = hinted_modalities & {
                        mod for mods in option_modalities for mod in mods
                    }
                    if not covered_modalities:
                        continue
            else:
                if registration and len(hinted_modalities) > 1:
                    if spec.id in curation.SINGLE_MODAL_REGISTRATION_MODELS:
                        continue
                    has_cross_signal = (
                        spec.id in curation.CROSS_MODAL_REGISTRATION_MODELS
                        or bool(meta_words_raw & {"multimodal", "cross"})
                    )
                    if not (
                        has_cross_signal
                        and all(
                            meta_words_raw & inputs.MODALITY_SYNONYMS[m]
                            for m in hinted_modalities
                        )
                    ):
                        continue
                    covered_modalities = set(hinted_modalities)
                else:
                    # Without declared inputs, modalities named in the metadata stand in for
                    # them. Metadata that names none keeps the model, without the modality score.
                    declared_mods = {
                        mod for mod, words in inputs.MODALITY_SYNONYMS.items()
                        if meta_words_raw & words
                    }
                    covered_modalities = hinted_modalities & declared_mods
                    if declared_mods and not covered_modalities:
                        continue

        all_label_words = {word for _, label_name in spec.labels for word in _words(label_name)}
        atlas_terms: set[str] = set()
        if len(all_label_words & _ABDOMINAL_ANATOMY_MARKERS) >= 3:
            atlas_terms.update({"abdominal", "abdomen", "organ", "organs"})
        if len(all_label_words & _VISCERAL_ORGAN_MARKERS) >= 3:
            atlas_terms.update({"organ", "organs"})
        meta_words = meta_words_raw | atlas_terms
        id_label_words = _words(f"{spec.id} {spec.label}")
        hit_terms = [t for t in search_terms if _satisfies_token(meta_words, t)]
        matched_labels: dict[str, str] = {}
        label_hits: set[str] = set()
        for value, name in spec.labels:
            name_words = _words(name)
            matched_here = [t for t in search_terms if _satisfies_token(name_words, t)]
            if matched_here:
                label_hits.update(matched_here)
                specific_terms = [t for t in search_terms if t not in _REGION_MODIFIERS]
                if all(_satisfies_token(name_words, t) for t in (specific_terms or search_terms)):
                    matched_labels[str(value)] = name
        covered = set(hit_terms) | label_hits
        if not covered and (spec.task not in hinted_tasks or (clinical_terms and not registration)):
            continue

        reasons: list[str] = []
        score = 0.0
        covered_weight = sum(_term_weight(t) for t in covered)
        score += 48.0 * (covered_weight / total_term_weight)
        for t in covered:
            w = _term_weight(t)
            if t in id_label_words:
                score += 12.0 * w
            elif _satisfies_token(id_label_words, t):
                score += 8.0 * w
            elif t in meta_words:
                score += 6.0 * w
            else:
                score += 4.0 * w
        if matched_labels:
            # A numbered or sided rib is a rib. A rib fracture is a different target.
            exact = any(
                all(word.isdigit() or word in {"left", "right"} or _word_matches(search_terms, word)
                    for word in _words(name))
                for name in matched_labels.values()
            )
            score += 20.0 if exact else 5.0
            sample = ", ".join(list(matched_labels.values())[:3])
            reasons.append(f"declares matching labels ({sample})")
        elif hit_terms:
            reasons.append(f"matches {', '.join(sorted(hit_terms)[:4])}")
        if hinted_tasks:
            if spec.task in hinted_tasks:
                score += 22.0
                reasons.append(f"task is {spec.task}")
            else:
                score -= 35.0
        if covered_modalities:
            score += 18.0 * len(covered_modalities) / len(hinted_modalities)
            reasons.append("matches modality")
        if model_fits is True:
            score += 5.0
            reasons.append("fits available memory")
        elif model_fits is False:
            score -= 10.0
        if is_cached:
            score += 3.0
            reasons.append("weights cached" if spec.requires_weights else "weight-free")
        if spec.cohort is not None:
            score += 1.0

        if score <= 0:
            continue
        rec: ModelRecommendation = {
            "id": spec.id,
            "label": spec.label,
            "task": spec.task,
            "family": members.get(_runtime_package(spec)),
            "summary": spec.summary,
            "score": round(score, 2),
            "reasons": reasons,
            "matched_labels": matched_labels,
            "peak_memory_gb": mem_check["effective_peak_memory_gb"],
            "fits_memory": model_fits,
            "weights_cached": is_cached,
            "cohort_supported": spec.cohort is not None,
            "trainable": spec.train is not None,
            "species": spec.effective_species(),
        }
        if spec.tier is not None:
            rec["tier"] = spec.tier
        if (superseded_by := spec.effective_superseded_by()) is not None:
            rec["superseded_by"] = superseded_by
        if dicom_plans is not None:
            rec["dicom_matches"] = dicom_plans
        ranked.append((score, spec.id, rec))

    ranked.sort(key=lambda item: (-item[0], item[1]))
    top = [item[2] for item in ranked[:limit]]
    result: RecommendationPayload = {
        "goal": goal,
        "recommendations": top,
        "total_matches": len(ranked),
        "available_memory_gb": available_gb,
        "discovery_errors": discovery.errors,
        "discovery_warnings": discovery.warnings,
    }
    if dicom_series is not None:
        result["dicom_series"] = dicom_series
    return result


def discover_cohort(
    model_id: str, directory: str | Path, *, root: str | Path | None = None,
) -> CohortPlan:
    """Group nested DICOM series by study and report eligibility without writing files."""
    return plan_dicom_cohort(model_id, directory, None, root=root)


def prepare_cohort(
    model_id: str, directory: str | Path, output_dir: str | Path, *, root: str | Path | None = None,
) -> CohortPlan:
    """Convert unambiguous studies into a new directory and write the verified case list.

    Models with a cohort adapter produce cases.json for start_cohort. Other models
    produce runs.json with individual run_model requests. No inference runs here.
    """
    return plan_dicom_cohort(model_id, directory, output_dir, root=root)


def list_checkpoints(model_id: str | None = None) -> CheckpointListPayload:
    """List checkpoint source references without downloading, loading or qualifying them.

    Source references do not register models. ``runner_installed`` reports
    discovery of the corresponding named runner only, not asset readiness.
    ``model_id`` filters references even when that optional runner is absent.
    """
    installed = registry.discover().models
    return {
        "checkpoints": [
            {"id": item.id, "label": item.label, "model_id": item.model_id,
             "source_url": item.source_url, "dataset": item.dataset,
             "input_channels": list(item.input_channels), "integration": item.integration,
             "asset_hint": item.asset_hint, "runner_installed": item.model_id in installed,
             "qualification": "not_assessed_by_catalog"}
            for item in catalog.CHECKPOINTS
            if model_id is None or item.model_id == model_id
        ],
        "notice": "Source metadata only. Entries do not establish staged assets, checkpoint "
                  "compatibility, numerical parity or clinical validity. "
                  "No downloads are performed.",
    }


def describe_model(model_id: str) -> ModelDescription:
    """Describe one model and the keyword arguments accepted by its runner.

    ``parameters`` is read from the runner's signature, so this imports the
    runner's module. Each row gives the parameter name, whether it is required,
    its default, annotation and provider-authored argument description.
    ``instructions`` retains the full runner docstring, including units, geometry,
    ranges and failure conditions where the provider documents them.

    Raises:
        LookupError: ``model_id`` is not a discovered model.
    """
    spec = registry.get_model(model_id)
    members = families.family_index(families.families())
    return {
        **spec.to_payload(),
        "family": members.get(_runtime_package(spec)),
        "parameters": registry.parameters(spec),
        "preparation_parameters": registry.preparation_parameters(spec),
        "train_parameters": registry.train_parameters(spec),
        "instructions": inspect.getdoc(registry.resolve(spec.run)),
        "labels": {str(value): name for value, name in spec.labels} or None,
        "example_arguments": spec.example(),
        **memory.peak_info(spec.id, spec.version, spec.peak_memory_gb),
    }

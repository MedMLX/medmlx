"""Shared actions for Python, command-line and MCP clients.

Model arguments and results retain each provider's declared units and geometry.
The orchestration layer does not resample images or select a substitute backend.
"""

from __future__ import annotations

import builtins
import gzip
import inspect
import json
import math
import re
import struct
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from multiprocessing.connection import Connection, Pipe
from pathlib import Path
from threading import Lock, Timer
from types import TracebackType
from typing import Literal, Self, cast, get_args, get_origin

from medmlx_core.cli import annotation_members, evaluate_annotation
from medmlx_core.declarations import EstimateImage, ImageInput
from medmlx_core.outputs import Artifact, validate_outputs
from medmlx_core.weights import cached_weights, weights_repo
from packaging.utils import canonicalize_name

from medmlx import (
    catalog,
    cohort,
    dicom_run,
    dicom_seg,
    families,
    inputs,
    memory,
    output_runner,
    outputs,
    registry,
)
from medmlx.cohort_qc import qc_cohort as qc_cohort
from medmlx.dicom_cohort import plan as plan_dicom_cohort
from medmlx.jobs import Jobs
from medmlx.payloads import (
    MAX_COHORT_BATCH_SIZE,
    CheckpointListPayload,
    CohortPlan,
    CohortProgress,
    DicomSeries,
    ExportedDicomSeg,
    ImageCheck,
    JobPayload,
    JsonValue,
    MemoryStatus,
    MlxProbe,
    ModelDescription,
    ModelListItem,
    ModelListPayload,
    ModelReadiness,
    ModelRecommendation,
    OutputNamesFrom,
    OutputSummary,
    PackageListPayload,
    PathCheck,
    ReadinessPayload,
    RecommendationPayload,
    RunCheck,
    SegmentAlgorithmType,
    UnmatchedInputs,
    WeightsCheck,
    WorkerError,
)
from medmlx.probe import runtime_info
from medmlx.restricted import is_path_key
from medmlx.setup import DownloadProgress as DownloadProgress
from medmlx.setup import list_setup_plans as list_setup_plans
from medmlx.setup import setup_all as setup_all
from medmlx.setup import setup_model as setup_model
from medmlx.setup import setup_plan as setup_plan

_NIFTI_SUFFIXES = (".nii", ".nii.gz")

_SCALARS: tuple[object, ...] = (bool, int, float)

_MLX_HINT = "Use macOS arm64 (Apple Silicon) with MLX installed and Metal available."


def _canonical(name: str | None) -> str:
    return "" if name is None else canonicalize_name(name)


def _runtime_package(spec: registry.ModelSpec) -> str:
    """Attribute models to their declaring distribution."""
    return _canonical(spec.package)


def list_packages() -> PackageListPayload:
    """Describe the optional runtime families, what is installed and what each declares.

    ``families`` lists the ``segment``, ``generate`` and ``vision`` extras. Each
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
    frozenset({"tumor", "tumors", "tumour", "tumours"}),
    frozenset({"lesion", "lesions"}),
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
    "show", "that", "the", "to", "two", "use", "volume", "volumes", "want", "which", "with",
    "3d", "2d",
})
_REGION_MODIFIERS = frozenset({
    "abdomen", "abdominal", "body", "chest", "head", "neck", "pelvic", "pelvis", "thoracic",
    "torso", "whole",
})
_MODALITY_HINTS: dict[str, str] = {
    "ct": "ct",
    "cta": "ct",
    "ctpa": "ct",
    "cbct": "ct",
    "mri": "mri",
    "mr": "mri",
    "mra": "mri",
    "pet": "pet",
    "xray": "radiograph",
    "cxr": "radiograph",
    "radiograph": "radiograph",
    "radiographs": "radiograph",
}
_MODALITY_SYNONYMS: dict[str, frozenset[str]] = {
    "ct": frozenset({"ct", "cta", "ctpa", "cbct"}),
    "mri": frozenset({"mri", "mr", "mra"}),
    "pet": frozenset({"pet", "fdg"}),
    "radiograph": frozenset({"xray", "cxr", "radiograph", "radiographs"}),
}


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
    return _weights(spec, None, Path.cwd())["source"] == "cache"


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


def list_models(
    task: str | None = None, family: str | None = None, *, query: str | None = None,
    output_label: str | None = None, cohort: bool | None = None,
    modality: str | None = None, available_inputs: list[ImageInput] | None = None,
    dicom_series: list[DicomSeries] | None = None,
    fits_memory: bool | None = None, cached: bool | None = None,
    trainable: bool | None = None,
) -> ModelListPayload:
    """List installed model declarations and every failed declaration.

    Args:
        task: Keep only models whose declared ``task`` equals this string.
        family: Keep only models whose runtime belongs to this extra
            (``segment``, ``generate`` or ``vision``). Models outside every
            family have ``family`` of ``None`` and never match a family filter.
        query: Match all words (with clinical synonym expansion) across ID, title,
            task, package, summary and at most one declared output label. Word order,
            case and separators are ignored.
        output_label: Require the same set of words as one complete declared label.
        cohort: True selects models with a cohort loader, False those without one.
        modality: Require this modality in an input option, including multi-image options.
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

    Returns:
        ``models`` contains one row per matching declaration, ranked by relevance when
        ``query`` or ``output_label`` is provided. Text searches include ``matched_labels``
        keyed by label value, empty for a metadata-only match.
        Input filters return only matching options. Models without declared image
        requirements appear only when neither input filter is set. With a query
        or output label, ``unmatched_inputs`` lists unmet alternatives by study.
        Discovery errors and warnings are always returned unfiltered.
    """
    terms = _search_terms("query", query)
    label_terms = _search_terms("output_label", output_label)
    if dicom_series is not None and available_inputs is not None:
        raise ValueError("Choose either dicom_series or available_inputs")
    groups = inputs.studies(dicom_series) if dicom_series is not None else None
    available = inputs.inventory(available_inputs)
    if modality is not None:
        modality = modality.strip().casefold()
        if not modality:
            raise ValueError("modality must be non-empty text")
    discovery = registry.discover()
    members = families.family_index(families.families())
    mem_snapshot = memory.ReadinessMemory() if fits_memory is not None else None
    scored_rows: list[tuple[float, str, ModelListItem]] = []
    unmatched: list[UnmatchedInputs] = []
    for spec in discovery.models.values():
        if task is not None and spec.task != task:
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
                       if inputs.matches(option, modality, None)]
            if not options:
                continue
            explain = bool(terms or label_terms)
            if groups is not None:
                accepted, plans = inputs.dicom_matches(options, groups)
                if explain:
                    matched_uids = {plan["study_uid"] for plan in plans}
                    for uid, entries in groups.items():
                        if uid not in matched_uids:
                            unmatched.append(inputs.unmet(
                                spec.id, options, uid, [facts for _, facts in entries],
                            ))
                options, row["dicom_matches"] = accepted, plans
            elif available is not None:
                accepted = [option for option in options if inputs.matches(option, None, available)]
                if explain and not accepted:
                    unmatched.append(inputs.unmet(spec.id, options, None, available))
                options = accepted
            if not options:
                continue
            row["input_requirements"] = options
        score = _relevance_score(spec, matched, terms, label_terms) if (terms or label_terms) else 0
        scored_rows.append((score, spec.id, row))
    if terms or label_terms:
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
    fits_memory: bool = False,
    cached_only: bool = False,
    limit: int = 5,
) -> RecommendationPayload:
    """Rank installed models for a clinical imaging goal using synonyms, inputs and memory.

    Args:
        goal: Plain-English clinical description, such as ``"segment HCC on abdominal CT"``.
        modality: Optional required input modality (e.g. ``"CT"``, ``"MRI"``).
        available_inputs: Optional available scans to filter compatible input requirements.
        dicom_series: Optional rows from ``list_dicom_series`` to match by study.
        task: Optional required model task.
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
    if dicom_series is not None and available_inputs is not None:
        raise ValueError("Choose either dicom_series or available_inputs")
    groups = inputs.studies(dicom_series) if dicom_series is not None else None
    available = inputs.inventory(available_inputs)
    norm_modality: str | None = None
    if modality is not None:
        norm_modality = modality.strip().casefold()
        if not norm_modality:
            raise ValueError("modality must be non-empty text")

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
    radiograph_words = _MODALITY_SYNONYMS["radiograph"]
    clinical_terms = {
        w for w in goal_words
        if w not in _GOAL_STOPWORDS
        and (w not in _TASK_HINTS or w in {"report", "reports", "radiomics"})
        and (w not in _MODALITY_HINTS or w in radiograph_words)
    }
    if {"radiomics", "mask"} <= goal_words:
        clinical_terms.add("mask")
    search_terms = (
        clinical_terms or {w for w in goal_words if w not in _GOAL_STOPWORDS} or goal_words
    )

    def _term_weight(term: str) -> float:
        if term in _PHRASE_SYNONYMS:
            return 2.0
        if term in radiograph_words:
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

    ranked: list[tuple[float, str, ModelRecommendation]] = []
    for spec in discovery.models.values():
        if task is not None and spec.task != task:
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
        if norm_modality is not None or available is not None or groups is not None:
            options = [option for option in options if inputs.matches(option, norm_modality, None)]
            if not options:
                continue
            if groups is not None:
                options, dicom_plans = inputs.dicom_matches(options, groups)
                if not options:
                    continue
            elif available is not None:
                options = [option for option in options if inputs.matches(option, None, available)]
                if not options:
                    continue

        meta_words = _words(
            f"{spec.id} {spec.label} {spec.task} {spec.package or ''} {spec.summary or ''}"
        )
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
            if exact and len(spec.labels) <= 10:
                score += 5.0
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
        elif spec.task == "generation" and not (goal_words & _GENERATION_INTENT):
            score -= 35.0
        if hinted_modalities:
            # Both modalities have to occur in one alternative for CT-to-MRI registration.
            matches_scan = any(
                hinted_modalities <= {img["modality"].casefold() for img in opt["images"].values()}
                for opt in options
            ) if options else all(
                meta_words & _MODALITY_SYNONYMS[mod] for mod in hinted_modalities
            )
            if matches_scan:
                score += 18.0
                reasons.append("matches modality")
            elif registration and options:
                continue
            elif options or any(
                meta_words & words
                for mod, words in _MODALITY_SYNONYMS.items() if mod not in hinted_modalities
            ):
                score -= 30.0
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
        }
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


def text_arguments(model_id: str, text: Mapping[str, str]) -> dict[str, JsonValue]:
    """Convert command-line text values to the types the model's runner declares.

    Each value is converted by its parameter's evaluated annotation, ignoring
    ``None``: an annotation that admits a string or path keeps the text, ``bool``
    accepts only ``true`` or ``false``, ``int`` takes an integer and ``float`` a
    finite number. In a union of strings and scalars such as ``str | int``, text
    that would parse as one of the scalars is ambiguous and rejected; other text
    stays a string. Ambiguous values, lists, mappings and unannotated parameters
    have to be given as JSON by the caller instead.

    Raises:
        LookupError: ``model_id`` is not a discovered model.
        ValueError: A name is not one of the runner's parameters, a value does
            not parse as its declared scalar type, or the type cannot be written
            as plain text.
    """
    spec = registry.get_model(model_id)
    runner = registry.resolve(spec.run)
    # Only the named parameters' annotations are evaluated. Adapters keep types
    # from their MLX modules (often the return type) behind TYPE_CHECKING so the
    # declaration stays importable on any host; evaluating the whole signature
    # would raise NameError for those.
    declared = inspect.signature(runner).parameters
    converted: dict[str, JsonValue] = {}
    for name, value in text.items():
        parameter = declared.get(name)
        if parameter is None or parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD,
        ):
            if name == "series_uid":
                converted[name] = value
                continue
            raise ValueError(
                f"{model_id} has no argument {name!r}; choose: {', '.join(declared)}"
            )
        converted[name] = _text_value(
            name, value, evaluate_annotation(runner, parameter.annotation)
        )
    return converted


def _is_text(member: object) -> bool:
    """Whether a plain string satisfies ``member``: ``str``, a path type or string literals."""
    if get_origin(member) is Literal:
        return all(isinstance(choice, str) for choice in get_args(member))
    kind = get_origin(member) or member
    # os.PathLike and pathlib paths define __fspath__ on the class; str does not.
    return kind is str or (isinstance(kind, type) and hasattr(kind, "__fspath__"))


def _text_value(name: str, value: str, annotation: object) -> JsonValue:
    members, _ = annotation_members(annotation)
    if any(_is_text(member) for member in members):
        # In a union such as ``str | int``, "3" could mean either member.
        scalars = [member for member in members if member in _SCALARS]
        if not any(_parses_as(member, value) for member in scalars):
            return value
        raise ValueError(
            f"Argument {name!r} has type {_spelled(annotation)}, so {value!r} is ambiguous; "
            f"pass it as JSON with {name}:={value} or {name}:='\"{value}\"'"
        )
    try:
        match members:
            case [builtins.bool]:
                if value not in ("true", "false"):
                    raise ValueError
                return value == "true"
            case [builtins.int]:
                return int(value)
            case [builtins.float]:
                number = float(value)
                if not math.isfinite(number):
                    raise ValueError
                return number
            case _:
                pass
    except ValueError:
        raise ValueError(
            f"Argument {name!r} expects {_spelled(annotation)}, got {value!r}"
        ) from None
    raise ValueError(
        f"Argument {name!r} has type {_spelled(annotation)}; pass it as JSON with {name}:=VALUE"
    )


def _parses_as(scalar: object, value: str) -> bool:
    try:
        _text_value("", value, scalar)
    except ValueError:
        return False
    return True


def _spelled(annotation: object) -> str:
    if annotation is inspect.Parameter.empty:
        return "no declared type"
    if isinstance(annotation, type):
        return annotation.__name__
    return str(annotation).replace("collections.abc.", "")


def _artifact_names(entry: Artifact) -> dict[int, str] | None:
    """Return an artifact's label names by value, or None when it assigns none.

    An empty ``labels`` list is a run that named no labels, so it gives an
    empty mapping rather than None.
    """
    assigned = entry.get("labels")
    return None if assigned is None else {row["value"]: row["name"] for row in assigned}


def _declared_names(
    model_id: str | None, labels: Mapping[int, str] | None,
) -> tuple[Mapping[int, str] | None, OutputNamesFrom]:
    """Names from ``model_id``'s declaration when given, otherwise ``labels`` without provenance."""
    if model_id is None:
        return labels, None
    declared = registry.get_model(model_id).label_names()
    return declared, "declaration" if declared else None


def _named_summary(
    path: str | Path, names: Mapping[int, str] | None, source: OutputNamesFrom,
    root: str | Path | None, kind: str | None = None, *, frame: int = 0,
    image_path: str | Path | None = None,
) -> OutputSummary:
    summary = outputs.summarize_output(
        path, labels=names, root=root, artifact_kind=kind, frame=frame, image_path=image_path,
    )
    summary["names_from"] = source
    return summary


def _role_output(
    paths: Mapping[str, str], artifacts: Mapping[str, Artifact], role: str,
) -> tuple[str, Mapping[int, str] | None, OutputNamesFrom, str | None]:
    """Return one role's path and the label names its artifact assigns.

    Raises:
        LookupError: ``role`` is not a key of ``paths``.
    """
    if role not in paths:
        available = ", ".join(sorted(paths)) or "none"
        raise LookupError(f"No output role {role!r}; available roles: {available}")
    entry = artifacts.get(role)
    names = None if entry is None else _artifact_names(entry)
    kind = entry["kind"] if entry else None
    return paths[role], names, None if names is None else "outputs", kind


def _job_metadata(
    jobs: Jobs, path: str | Path, *, job_id: str | None, model_id: str | None,
) -> tuple[Mapping[int, str] | None, OutputNamesFrom, str | None]:
    """Use the matching artifact type and names, or the declaration names for an unmatched file.

    Run outputs and ``path`` both resolve against the session root, so a
    symlink or ``./`` spelling still matches its artifact. A job that has not
    completed, or whose outputs failed validation, supplies no names.
    """
    if job_id is not None:
        job = jobs.get(job_id).to_payload()
        result = job.get("result")
        if job["state"] == "completed" and "outputs_error" not in job and isinstance(result, dict):
            paths, artifacts = validate_outputs(result)
            file = (jobs.root / Path(path).expanduser()).resolve()
            for role, entry in artifacts.items():
                names = _artifact_names(entry)
                candidate = (jobs.root / Path(paths[role]).expanduser()).resolve()
                if candidate == file:
                    if names is not None:
                        return names, "outputs", entry["kind"]
                    return None, None, entry["kind"]
    names, source = _declared_names(model_id, None)
    return names, source, None


def summarize_job_output(
    jobs: Jobs, path: str | Path, *, job_id: str | None, model_id: str | None,
    frame: int = 0, image_path: str | Path | None = None,
    _read_path: str | Path | None = None, _read_image_path: str | Path | None = None,
) -> OutputSummary:
    """Summarize an output for the MCP server, naming labels from a session job.

    Names come from ``job_id``'s artifact for ``path``, then from ``model_id``'s
    declaration. Paths resolve against the session root.

    Raises:
        LookupError: A job or model id is unknown.
        ValueError: Unsupported image or mask format.
        FileNotFoundError: ``path`` does not exist.
        ImportError: nibabel is not installed.
    """
    names, source, kind = _job_metadata(jobs, path, job_id=job_id, model_id=model_id)
    return output_runner.summarize_output(
        path if _read_path is None else _read_path,
        labels=names,
        names_from=source, artifact_kind=kind, frame=frame,
        image_path=image_path if _read_path is None else _read_image_path,
        root=jobs.root if _read_path is None else None,
    )


def preview_job_output_with_summary(
    jobs: Jobs, path: str | Path, *, job_id: str | None, model_id: str | None,
    image_path: str | Path | None, _read_path: str | Path | None = None,
    _read_image_path: str | Path | None = None, frame: int = 0,
    axis: outputs.PreviewAxis = "axial", slice_index: int | None = None,
    montage: int | None = None, window: outputs.PreviewWindow | None = None,
    focus_label: int | None = None, grid_overlay: bool = False,
) -> tuple[bytes, OutputSummary]:
    """Render the job preview and its structured report from the same volume and label map."""
    names, source, kind = _job_metadata(jobs, path, job_id=job_id, model_id=model_id)
    return output_runner.preview_with_summary(
        path if _read_path is None else _read_path,
        image_path=image_path if _read_path is None else _read_image_path,
        labels=names,
        names_from=source, artifact_kind=kind, frame=frame,
        axis=axis, slice_index=slice_index, montage=montage,
        window=window, focus_label=focus_label, grid_overlay=grid_overlay,
        root=jobs.root if _read_path is None else None,
    )


def summarize_output(
    path: str | Path, *, model_id: str | None = None, root: str | Path | None = None,
    labels: Mapping[int, str] | None = None, frame: int = 0,
    image_path: str | Path | None = None,
) -> OutputSummary:
    """Summarize NIfTI intensities or label volumes, or count labels in a PNG mask.

    For NIfTI, shape retains all axes and measurements describe the selected
    zero-based frame. The fourth axis varies fastest for higher-dimensional files.
    ``model_id`` names labels from that model's declaration and sets
    ``names_from`` to ``declaration``; otherwise ``labels`` supplies names and
    ``names_from`` is None. Supply ``image_path`` on a matching 3D NIfTI grid to
    include per-label ROI intensity statistics, 3D bounding box, centroid,
    equivalent diameter and axial longest diameter. Relative paths resolve against
    ``root`` (the current directory by default). ``RunResult.summarize`` names
    labels from a run's own outputs instead.

    Raises:
        LookupError: ``model_id`` is unknown.
        ValueError: Unsupported image or mask format or mismatched grids.
        FileNotFoundError: ``path`` does not exist.
        ImportError: nibabel is not installed.
    """
    names, source = _declared_names(model_id, labels)
    return _named_summary(path, names, source, root, frame=frame, image_path=image_path)


def preview_output(
    path: str | Path, *, model_id: str | None = None, image_path: str | Path | None = None,
    root: str | Path | None = None, labels: Mapping[int, str] | None = None, frame: int = 0,
    axis: outputs.PreviewAxis = "axial", slice_index: int | None = None,
    montage: int | None = None, window: outputs.PreviewWindow | None = None,
    focus_label: int | None = None, grid_overlay: bool = False,
) -> bytes:
    """Render NIfTI slice(s) as PNG bytes with a label legend, over ``image_path`` when given.

    For NIfTI, frame selects the same zero-based frame in the output and any
    multiframe background. A static background applies to every output frame.
    A model declaration or an explicit ``labels`` map supplies the legend names,
    as in ``summarize_output``. PNG text fields contain
    ``labels`` as JSON and ``names_from`` as ``declaration`` or ``null``.

    Raises:
        LookupError: ``model_id`` is unknown.
        ValueError: Unsupported image format, invalid preview options or mismatched grids.
        FileNotFoundError: A path does not exist.
        ImportError: nibabel or Pillow is not installed.
    """
    png, _ = preview_with_summary(
        path, model_id=model_id, image_path=image_path, root=root, labels=labels, frame=frame,
        axis=axis, slice_index=slice_index, montage=montage, window=window,
        focus_label=focus_label, grid_overlay=grid_overlay,
    )
    return png


def preview_with_summary(
    path: str | Path, *, model_id: str | None = None, image_path: str | Path | None = None,
    root: str | Path | None = None, labels: Mapping[int, str] | None = None, frame: int = 0,
    axis: outputs.PreviewAxis = "axial", slice_index: int | None = None,
    montage: int | None = None, window: outputs.PreviewWindow | None = None,
    focus_label: int | None = None, grid_overlay: bool = False,
) -> tuple[bytes, OutputSummary]:
    """Return the rendered PNG and measurements from the same selected frame."""
    names, source = _declared_names(model_id, labels)
    return outputs.preview_with_summary(
        path, image_path=image_path, labels=names, names_from=source, root=root, frame=frame,
        axis=axis, slice_index=slice_index, montage=montage, window=window,
        focus_label=focus_label, grid_overlay=grid_overlay,
    )


def export_dicom_seg(
    mask_path: str | Path,
    dicom_dir: str | Path,
    output_path: str | Path,
    *,
    series_uid: str | None = None,
    model_id: str | None = None,
    labels: Mapping[int, str] | None = None,
    series_description: str | None = None,
    algorithm_type: SegmentAlgorithmType | None = None,
    root: str | Path | None = None,
) -> ExportedDicomSeg:
    """Export a 3D NIfTI segmentation mask as a bit-packed ``BINARY`` DICOM SEG file.

    ``model_id`` names labels from that model's declaration, sets
    ``names_from`` to ``declaration``, and defaults ``algorithm_type`` to
    ``"AUTOMATIC"``; otherwise ``labels`` supplies names, ``names_from`` is
    None, and ``algorithm_type`` defaults to ``"MANUAL"`` (no AI algorithm
    identification). Pass ``algorithm_type`` explicitly (``"AUTOMATIC"``,
    ``"SEMIAUTOMATIC"``, or ``"MANUAL"``) to override. ``RunResult`` and
    ``CaseResult`` ``export_dicom_seg`` methods name labels from run outputs.
    The NIfTI mask must align physically with the source DICOM series without
    resampling; existing output entries are never replaced. Relative paths
    resolve against ``root`` (the current directory by default).

    Raises:
        LookupError: ``model_id`` is unknown.
        FileNotFoundError: ``mask_path`` does not exist.
        NotADirectoryError: ``dicom_dir`` is not a folder.
        FileExistsError: ``output_path`` already exists (including a symlink).
        ValueError: Invalid mask, empty mask, mismatched geometry, missing DICOM
            frame of reference, invalid ``algorithm_type``, or non-``.dcm`` path.
        ImportError: ``highdicom``, ``pydicom``, ``SimpleITK``, or ``nibabel`` is missing.
    """
    names, source = _declared_names(model_id, labels)
    return dicom_seg.export_dicom_seg(
        mask_path,
        dicom_dir,
        output_path,
        series_uid=series_uid,
        labels=names,
        names_from=source,
        series_description=series_description,
        algorithm_name=model_id,
        algorithm_type=algorithm_type,
        root=root,
    )


def export_job_dicom_seg(
    jobs: Jobs,
    mask_path: str | Path,
    dicom_dir: str | Path,
    output_path: str | Path,
    *,
    job_id: str | None = None,
    model_id: str | None = None,
    series_uid: str | None = None,
    series_description: str | None = None,
    algorithm_type: SegmentAlgorithmType | None = None,
    _read_mask_path: str | Path | None = None,
    _read_dicom_dir: str | Path | None = None,
    _write_output_path: str | Path | None = None,
) -> ExportedDicomSeg:
    """Export a NIfTI mask as DICOM SEG in the supervised parser process for MCP callers."""
    names, source, kind = _job_metadata(jobs, mask_path, job_id=job_id, model_id=model_id)
    algorithm_name = model_id or (jobs.get(job_id).model_id if job_id is not None else None)
    return output_runner.export_dicom_seg(
        mask_path if _read_mask_path is None else _read_mask_path,
        dicom_dir if _read_dicom_dir is None else _read_dicom_dir,
        output_path if _write_output_path is None else _write_output_path,
        series_uid=series_uid,
        labels=names,
        names_from=source,
        artifact_kind=kind,
        series_description=series_description,
        algorithm_name=algorithm_name,
        algorithm_type=algorithm_type,
        root=jobs.root if _read_mask_path is None else None,
    )


def _root_directory(root: str | Path | None) -> Path:
    """Resolve a run root, expanding ``~``; the current directory when ``root`` is None.

    Raises:
        NotADirectoryError: The root is not an existing directory.
    """
    directory = Path.cwd() if root is None else Path(root).expanduser().resolve()
    if not directory.is_dir():
        raise NotADirectoryError(directory)
    return directory


def _install_check(
    spec: registry.ModelSpec, mlx: MlxProbe, snapshot: memory.ReadinessMemory,
) -> ModelReadiness:
    """Combine the provider/import check with the shared Metal probe for one model."""
    runtime = registry.readiness(spec)
    ready = runtime["ready"]
    hint = runtime["setup_hint"]
    reasons = [str(runtime["reason"])] if runtime["reason"] else []
    if not mlx["usable"]:
        ready = False
        hint = hint or _MLX_HINT
        reasons.append(f"MLX is not usable: {mlx.get('reason')}")
    return {
        "id": spec.id, "runtime_ready": ready, "reason": "; ".join(reasons) or None,
        "setup_hint": hint, "weights": _weights(spec, None, Path.cwd()),
        "memory": snapshot.check(spec.id, spec.version, spec.peak_memory_gb),
    }


def model_readiness(model_ids: Sequence[str] | None = None) -> ReadinessPayload:
    """Check that models are installed and that MLX can use Metal, without running them.

    ``runtime_ready`` combines the provider's ``readiness`` (or, without one, an
    import of its runner) with the Metal probe. ``weights`` says where a run
    without ``weights_path`` would get its weights and ``memory`` whether a run
    would be admitted now. Use ``check_run`` to check one run's arguments.

    Args:
        model_ids: Models to check; all discovered models when omitted or empty.

    Raises:
        LookupError: A requested id is not discovered.
    """
    discovery = registry.discover()
    specs = [discovery.get_model(model_id) for model_id in model_ids] if model_ids else (
        discovery.models.values()
    )
    mlx = runtime_info()["mlx"]
    rows: list[ModelReadiness] = []
    if specs:
        snapshot = memory.ReadinessMemory()
        rows = [_install_check(spec, mlx, snapshot) for spec in specs]
    return {"mlx_usable": mlx["usable"], "models": rows}


def check_run(
    model_id: str,
    /,
    *,
    root: str | Path | None = None,
    **arguments: JsonValue,
) -> RunCheck:
    """Check one run of a model without inference, downloads or output writes.

    The keyword arguments are the runner's (plus optional ``series_uid`` when an
    image input is a multi-series DICOM folder); ``root`` is MedMLX's own. See
    ``check_run_arguments`` for the checks and the result.
    """
    return check_run_arguments(model_id, arguments, root=root)


def check_run_arguments(
    model_id: str,
    arguments: Mapping[str, JsonValue],
    *,
    root: str | Path | None = None,
    series_uid: dicom_run.SeriesUidInput = None,
    _inspect_dicom: bool = True,
) -> RunCheck:
    """Check one run given its runner arguments as a mapping, as the CLI and MCP do.

    ``run_ready=False`` identifies a known blocker. ``run_ready=True`` means every
    check passed: the runtime and Metal, argument binding, input and weight paths,
    weights supplied or already cached, and a readable NIfTI header for every input
    file. Otherwise ``run_ready=None``: no blocker was found, but something could
    not be checked, such as a non-NIfTI input or weights that the run would
    download first. A true ``run_ready`` does not prove that the weights and
    images are compatible.

    Input/weight parameters ending in ``_path``, ``_paths``, ``_dir``, ``_dirs``,
    ``_directory`` or ``_directories`` are checked for existence; output parameters
    are excluded. NIfTI inputs
    (``.nii``, ``.nii.gz``) have their headers read. Named channels declared
    on a shared grid must have matching shapes and affines. A name the runner lacks,
    ``root`` included, sets ``arguments_valid=False`` instead of raising.

    Args:
        model_id: The model to check.
        arguments: The runner's keyword arguments.
        root: Resolve relative paths against this directory, as runs do.

    Raises:
        LookupError: ``model_id`` is not discovered.
        NotADirectoryError: ``root`` is not an existing directory.
    """
    directory = _root_directory(root)
    spec = registry.get_model(model_id)
    mlx = runtime_info()["mlx"]
    snapshot = memory.ReadinessMemory()
    install = _install_check(spec, mlx, snapshot)
    reasons = [install["reason"]] if install["reason"] else []
    check: RunCheck = {
        "id": spec.id, "runtime_ready": install["runtime_ready"],
        "run_ready": None if install["runtime_ready"] else False, "reason": None,
        "setup_hint": install["setup_hint"], "arguments_valid": False, "path_checks": [],
        "weights": install["weights"], "image_checks": [], "memory": install["memory"],
    }
    try:
        runner = registry.resolve(spec.run)
        declared_params = inspect.signature(runner).parameters
        runner_args, resolved_series_uid = dicom_run.extract_series_uid(
            arguments, series_uid, declared_params=declared_params,
        )
        bound = inspect.signature(runner).bind(
            **registry.bound_arguments(spec, runner, runner_args),
        )
        bound.apply_defaults()
        values = dict(bound.arguments)
        same_grid = False
        if spec.input_requirements is not None and "image_paths" in values:
            same_grid = inputs.check_channels(
                json.loads(spec.input_requirements), values["image_paths"],
            )
        if spec.validate_arguments is not None:
            registry.resolve(spec.validate_arguments)(**values)
        check["path_checks"] = _check_paths(values, directory)
        check["weights"] = _weights(spec, values, directory)
        check["image_checks"] = _check_images(check["path_checks"])
        if _inspect_dicom:
            dicom_checks, dicom_reasons = dicom_run.check_dicom_inputs(
                values, directory, series_uid=resolved_series_uid, same_grid=same_grid,
            )
            check["image_checks"].extend(dicom_checks)
            if dicom_reasons:
                reasons.extend(dicom_reasons)
                check["run_ready"] = False
        if same_grid:
            from medmlx.grids import check_paths

            channels = cast(dict[str, str | Path], values["image_paths"])
            paths = {name: directory / Path(path).expanduser() for name, path in channels.items()}
            if all(path.is_file() for path in paths.values()):
                try:
                    check_paths(paths)
                except (ImportError, ValueError) as error:
                    reasons.append(str(error))
                    check["run_ready"] = False
        if spec.estimate_peak_bytes and install["runtime_ready"] and all(
            item["available"] for item in check["path_checks"]
        ) and all(image["valid"] for image in check["image_checks"]):
            images: list[EstimateImage] = [
                {"parameter": image["parameter"], "shape": image["shape"],
                 "spacing_mm": image.get("spacing_mm")}
                for image in check["image_checks"] if image["shape"] is not None
            ]
            predicted = registry.resolve(spec.estimate_peak_bytes)(
                arguments=values, images=images, device=mlx.get("device_info", {}),
            )
            if predicted is not None:
                if type(predicted) is not int or predicted <= 0:
                    raise ValueError("estimate_peak_bytes must return a positive int or None")
                snapshot.apply_estimate(check["memory"], predicted)
        check["arguments_valid"] = True
        _judge(check, reasons, {"weights_path", *(name for name, _ in spec.weights_from)})
    except (TypeError, ValueError, ImportError, AttributeError) as error:
        check["run_ready"] = False
        reasons.append(f"Invalid arguments: {error}")
    check["reason"] = "; ".join(reasons) or None
    return check


def _check_paths(arguments: dict[str, object], root: Path) -> list[PathCheck]:
    """Check conventional input/weight paths without reading data or writing outputs."""
    checks: list[PathCheck] = []
    for name, value in arguments.items():
        if value is None or name.startswith("output") or not is_path_key(name):
            continue
        plural = name.endswith(("_paths", "_dirs", "_directories", "_files"))
        if plural:
            if not isinstance(value, list | tuple | dict):
                raise ValueError(f"{name} must be a list of paths or map names to paths")
            values = _path_values(cast(object, value))
        else:
            values = [value]
        for item in values:
            if not isinstance(item, str | Path) or not str(item).strip():
                raise ValueError(f"{name} must contain non-empty paths")
            path = Path(item).expanduser()
            path = (root / path).resolve() if not path.is_absolute() else path.resolve()
            available = (
                path.is_dir()
                if name.endswith(("_dir", "_dirs", "_directory", "_directories"))
                else path.exists()
            )
            checks.append({"parameter": name, "path": path.as_posix(), "available": available})
    return checks


def memory_status() -> MemoryStatus:
    """Report this Mac's memory and every MedMLX model run holding it, from any session."""
    return memory.status()


def _judge(row: RunCheck, reasons: list[str], weight_arguments: set[str]) -> None:
    """Set ``run_ready`` from the run, path, weight and image checks of one bound run.

    Memory only adds a reason: a peak above the available memory does not block the run.
    ``weight_arguments`` names the parameters that hold weight folders; they are
    checked as weights, not reported as unchecked inputs.
    """
    blockers: list[str] = []
    running = row["memory"]["other_runs"]
    if len(running) >= memory.max_runs():
        blockers.append("Another MedMLX model is running on this Mac: "
                        + ", ".join(run["model_id"] for run in running))
    if row["memory"]["fits"] is False:
        reasons.append(f"Needs about {row['memory']['effective_peak_memory_gb']} GB at peak "
                       f"and about {row['memory']['available_gb']} GB is available; "
                       "the run is not blocked")
    missing = [item["path"] for item in row["path_checks"] if not item["available"]]
    if missing:
        blockers.append("Unavailable input/weight paths: " + ", ".join(missing))
    if row["weights"]["source"] == "manual":
        blockers.append("This model needs a local weights_path folder")
    unreadable_nifti = [
        f"{item['path']} ({item['reason']})"
        for item in row["image_checks"]
        if not item["valid"] and item["path"].lower().endswith(_NIFTI_SUFFIXES)
    ]
    if unreadable_nifti:
        blockers.append("Unreadable NIfTI inputs: " + ", ".join(unreadable_nifti))
    unreadable_dicom = [
        f"{item['path']} ({item['reason']})"
        for item in row["image_checks"]
        if not item["valid"] and not item["path"].lower().endswith(_NIFTI_SUFFIXES)
    ]
    if unreadable_dicom:
        blockers.append("Invalid DICOM inputs: " + ", ".join(unreadable_dicom))
    reasons.extend(blockers)
    if blockers:
        row["run_ready"] = False
        return
    if row["run_ready"] is False:
        return
    if row["weights"]["source"] == "download":
        reasons.append(
            "Weights are not cached; the run downloads them first (setup_model, "
            "`medmlx setup` or the setup_model MCP tool downloads them ahead of time)"
        )
    checked = {item["path"] for item in row["image_checks"]}
    unchecked = [
        item["path"] for item in row["path_checks"]
        if item["parameter"] not in weight_arguments and item["path"] not in checked
    ]
    if unchecked:
        reasons.append("Inputs that are not NIfTI files were not checked: " + ", ".join(unchecked))
    row["run_ready"] = None if unchecked or row["weights"]["source"] == "download" else True


def _weights(
    spec: registry.ModelSpec, arguments: dict[str, object] | None, root: Path,
) -> WeightsCheck:
    """Report where a run's weights would come from, without downloading anything.

    A workflow that declares ``weights_from`` takes one folder per weight argument,
    each defaulting to the named model's automatic download, so it has no single
    ``path``. Its ``source`` is ``"argument"`` when every folder is supplied, and
    otherwise the least ready omitted folder: ``"manual"``, ``"download"``, then
    ``"cache"``.
    """
    if not spec.requires_weights:
        return {"required": False, "source": None, "path": None}
    if spec.weights_from:
        values = arguments or {}
        omitted = [
            model_id for name, model_id in spec.weights_from
            if not (isinstance(value := values.get(name), str | Path) and str(value).strip())
        ]
        if omitted and (
            not spec.setup_supported or any(weights_repo(item) is None for item in omitted)
        ):
            source = "manual"
        elif any(cached_weights(item) is None for item in omitted):
            source = "download"
        else:
            source = "cache" if omitted else "argument"
        return {"required": True, "source": source, "path": None}
    supplied = (arguments or {}).get("weights_path")
    if isinstance(supplied, str | Path) and str(supplied).strip():
        path = Path(supplied).expanduser()
        path = path.resolve() if path.is_absolute() else (root / path).resolve()
        return {"required": True, "source": "argument", "path": path.as_posix()}
    if not spec.setup_supported or weights_repo(spec.id) is None:
        return {"required": True, "source": "manual", "path": None}
    folder = cached_weights(spec.id)
    if folder is None:
        return {"required": True, "source": "download", "path": None}
    return {"required": True, "source": "cache", "path": folder.as_posix()}


def _check_images(paths: list[PathCheck]) -> list[ImageCheck]:
    """Read the header of every available NIfTI input; other formats are left unchecked."""
    checks: list[ImageCheck] = []
    for item in paths:
        if not item["available"] or not item["path"].lower().endswith(_NIFTI_SUFFIXES):
            continue
        try:
            shape, spacing = _nifti_dimensions(item["path"])
        except (OSError, ValueError, EOFError, struct.error) as error:
            checks.append({"parameter": item["parameter"], "path": item["path"],
                           "shape": None, "valid": False, "reason": str(error)})
            continue
        checks.append({"parameter": item["parameter"], "path": item["path"],
                       "shape": shape, "spacing_mm": spacing, "valid": True, "reason": None})
    return checks


def nifti_shape(path: str | Path) -> list[int]:
    """Return a NIfTI-1 or NIfTI-2 image's dimensions from its header alone.

    Only the header is read; gzip-compressed files are decompressed as far as
    the header. Raises ``ValueError`` when the file is not a NIfTI image or
    declares impossible dimensions.
    """
    return _nifti_dimensions(path)[0]


def _nifti_dimensions(path: str | Path) -> tuple[list[int], list[float] | None]:
    """Read stored dimensions and spatial pixdim in mm without decoding any voxels."""
    path = Path(path)
    opener = gzip.open if path.name.lower().endswith(".gz") else open
    with opener(path, "rb") as stream:
        header = stream.read(540)
    for order in "<>":
        if (
            len(header) >= 348
            and struct.unpack(f"{order}i", header[:4])[0] == 348
            and header[344:348] in (b"n+1\0", b"ni1\0")
        ):
            dims = struct.unpack(f"{order}8h", header[40:56])
            zooms = struct.unpack_from(f"{order}3f", header, 80)
            unit = header[123] & 7
            break
        if (
            len(header) >= 540
            and struct.unpack(f"{order}i", header[:4])[0] == 540
            and header[4:8] in (b"n+2\0", b"ni2\0")
        ):
            dims = struct.unpack(f"{order}8q", header[16:80])
            zooms = struct.unpack_from(f"{order}3d", header, 112)
            unit = struct.unpack_from(f"{order}i", header, 500)[0] & 7
            break
    else:
        raise ValueError("not a NIfTI-1 or NIfTI-2 header")
    rank = dims[0]
    if not 1 <= rank <= 7 or any(size < 1 for size in dims[1:rank + 1]):
        raise ValueError(f"invalid NIfTI dimensions {list(dims)}")
    scale = {0: 1.0, 1: 1000.0, 2: 1.0, 3: 0.001}.get(unit)
    spacing = None
    if scale is not None and rank >= 3 and all(
        value > 0 and math.isfinite(value * scale) for value in zooms
    ):
        spacing = [value * scale for value in zooms]
    return [int(size) for size in dims[1:rank + 1]], spacing


def _path_values(value: object) -> list[object]:
    """The paths a path argument holds: one value, a list, or a name-to-path map.

    ``image_paths`` maps a model's channel names to files, so its values are paths.
    """
    if isinstance(value, dict):
        return list(cast(dict[object, object], value).values())
    if isinstance(value, list | tuple):
        return list(cast(Sequence[object], value))
    return [value]


def _iter_nested_paths(value: object) -> list[str]:
    """Collect non-empty string path candidates recursively through mappings and sequences."""
    found: list[str] = []
    if isinstance(value, str):
        stripped = value.strip()
        if stripped:
            found.append(stripped)
    elif isinstance(value, Mapping):
        for item in cast(Mapping[object, object], value).values():
            found.extend(_iter_nested_paths(item))
    elif isinstance(value, list | tuple):
        for item in cast(Sequence[object], value):
            found.extend(_iter_nested_paths(item))
    return found


def _collect_outside(value: object, root: Path, outside: list[str]) -> None:
    if isinstance(value, Mapping):
        for key, item in cast(Mapping[object, object], value).items():
            key_str = str(key)
            if is_path_key(key_str):
                for text in _iter_nested_paths(item):
                    candidate = Path(text).expanduser()
                    resolved = (
                        candidate.resolve()
                        if candidate.is_absolute()
                        else (root / candidate).resolve()
                    )
                    if not resolved.is_relative_to(root):
                        outside.append(resolved.as_posix())
            elif isinstance(item, Mapping | list | tuple):
                _collect_outside(cast(object, item), root, outside)
    elif isinstance(value, list | tuple):
        for item in cast(Sequence[object], value):
            if isinstance(item, Mapping | list | tuple):
                _collect_outside(cast(object, item), root, outside)


def paths_outside(arguments: dict[str, JsonValue], root: Path) -> list[str]:
    """Return argument paths, outputs included, that resolve outside ``root``.

    Checks path-named arguments (``*_path``, ``*_paths``, ``*_dir``, ``*_dirs``,
    ``*_directory``, ``*_directories``, ``*_file``, ``*_files``, ``mask``, ``checkpoint``)
    at any nesting depth, resolving
    symlinks and stripping whitespace before comparing against ``root``.
    """
    root = root.resolve()
    outside: list[str] = []
    _collect_outside(arguments, root, outside)
    return outside


def start_setup(jobs: Jobs, model_id: str) -> JobPayload:
    """Start a supervised job that pre-downloads one model's weights.

    The job's result is the model's ``SetupResult``; its log tail shows download
    status lines and JSON byte events. Downloads share the managed cache and
    resume after interruption.

    Raises:
        LookupError: ``model_id`` is not a discovered model.
        ValueError: The model needs manual assets and cannot be prepared automatically.
    """
    plan = setup_plan(model_id)
    if not plan["supported"]:
        raise ValueError(f"{model_id} does not support automatic setup: {plan['message']}")
    # Downloads do not load a model, so they do not claim memory.
    return jobs.start(
        model_id, "medmlx.setup:prepare", {"model_id": model_id}, holds_memory=False,
    ).to_payload()


def start_model(
    jobs: Jobs,
    model_id: str,
    arguments: dict[str, JsonValue],
    *,
    series_uid: dicom_run.SeriesUidInput = None,
) -> JobPayload:
    """Bind a runner's arguments and check Metal before starting a worker.

    The arguments are only bound to the runner's signature (names and arity);
    their values are validated by the runner itself in the worker. Any image
    argument pointing to a DICOM series folder is converted in a worker-owned
    temporary directory and, when the run produces a 3D NIfTI mask, exported as
    ``seg.dcm`` beside it.

    Returns:
        The job payload, which may already be finished; poll ``jobs`` for completion.

    Raises:
        LookupError: ``model_id`` is not a discovered model.
        ValueError: ``arguments`` do not match the runner's signature or
            ``series_uid`` is invalid.
        RuntimeError: MLX Metal is not usable on this host.
    """
    spec = registry.get_model(model_id)
    runner = registry.resolve(spec.run)
    declared_params = inspect.signature(runner).parameters
    runner_args, resolved_series_uid = dicom_run.extract_series_uid(
        arguments, series_uid, declared_params=declared_params,
    )
    bound_args = registry.bound_arguments(spec, runner, runner_args)
    try:
        inspect.signature(runner).bind(**bound_args)
    except TypeError as error:
        raise ValueError(f"Invalid arguments for {model_id}: {error}") from error
    mlx = runtime_info()["mlx"]
    if not mlx["usable"]:
        raise RuntimeError(f"MLX is not usable: {mlx.get('reason')}. {_MLX_HINT}")
    job = jobs.start(
        model_id, spec.run, bound_args, peak_memory_gb=spec.peak_memory_gb, version=spec.version,
        series_uid=resolved_series_uid, dicom_wrap=True,
    )
    return job.to_payload()


class ModelRunError(RuntimeError):
    """A model run that failed or was cancelled, with the worker's reported error.

    ``category`` names the shared ``medmlx_core`` error the provider raised
    (``InvalidInputError``, ``AssetNotReadyError``, ``MissingDependencyError``
    or ``ModelExecutionError``), or is None for other exceptions, crashes and
    cancellations. ``error_type`` is the raised class name and ``hint`` the
    provider's setup hint, when reported. ``job`` is the final job payload,
    including its log tail.
    """

    def __init__(self, job: JobPayload) -> None:
        """Keep the job's identity and reported error; the message names the model."""
        error = job.get("error")
        self.job = job
        self.job_id = job["job_id"]
        self.model_id = job["model_id"]
        self.state = job["state"]
        self.error_type = error["type"] if error else None
        self.category = error.get("category") if error else None
        self.hint = error.get("hint") if error else None
        message = error["message"] if error else f"Worker exited with {job['exit_code']}"
        super().__init__(f"{self.model_id}: {message}")


@dataclass(frozen=True)
class CaseResult:
    """One case of a cohort run, in input order.

    ``index`` is the case's position in the submitted ``cases``. ``ok`` is False
    when the case raised; ``error`` then holds the worker's error packet (type,
    message and, when known, category and hint) and ``outputs``, ``artifacts`` and
    ``details`` are empty. For a successful case ``outputs`` and ``artifacts`` are
    checked with ``validate_outputs`` exactly as for a single run, and ``result``
    is the provider's raw case result. A case whose provider reported invalid
    output metadata stays ``ok`` with ``outputs`` and ``artifacts`` empty, as
    for a single run's ``outputs_error``: ``outputs_error`` gives the reason and
    the unchecked values stay in ``result``. ``root`` is the run's root, which
    relative ``outputs`` paths resolve against.
    """

    index: int
    ok: bool
    outputs: dict[str, str]
    artifacts: dict[str, Artifact]
    details: JsonValue
    error: WorkerError | None
    outputs_error: str | None
    result: JsonValue
    root: Path
    stage_seconds: dict[str, float] = field(default_factory=dict[str, float])
    case_id: str | None = None
    model_id: str | None = None

    def summarize(
        self, role: str, *, frame: int = 0, image_path: str | Path | None = None,
    ) -> OutputSummary:
        """Summarize this case's output ``role``; see ``RunResult.summarize``."""
        path, names, source, kind = _role_output(self.outputs, self.artifacts, role)
        return _named_summary(
            path, names, source, self.root, kind, frame=frame, image_path=image_path,
        )

    def preview(
        self, role: str, image_path: str | Path | None = None, *, frame: int = 0,
        axis: outputs.PreviewAxis = "axial", slice_index: int | None = None,
        montage: int | None = None, window: outputs.PreviewWindow | None = None,
        focus_label: int | None = None, grid_overlay: bool = False,
    ) -> bytes:
        """Render this case's output ``role``; see ``RunResult.preview``."""
        path, names, source, kind = _role_output(self.outputs, self.artifacts, role)
        return outputs.preview_output(
            path, image_path=image_path, labels=names, names_from=source, root=self.root,
            artifact_kind=kind, frame=frame, axis=axis, slice_index=slice_index,
            montage=montage, window=window, focus_label=focus_label, grid_overlay=grid_overlay,
        )

    def export_dicom_seg(
        self,
        role: str,
        dicom_dir: str | Path,
        output_path: str | Path,
        *,
        series_uid: str | None = None,
        series_description: str | None = None,
        algorithm_type: SegmentAlgorithmType | None = None,
    ) -> ExportedDicomSeg:
        """Export this case's output ``role`` as a DICOM SEG file; see ``RunResult``."""
        path, names, source, kind = _role_output(self.outputs, self.artifacts, role)
        return dicom_seg.export_dicom_seg(
            path,
            dicom_dir,
            output_path,
            series_uid=series_uid,
            labels=names,
            names_from=source,
            artifact_kind=kind,
            series_description=series_description,
            algorithm_name=self.model_id,
            algorithm_type=algorithm_type,
            root=self.root,
        )

    @classmethod
    def from_entry(
        cls, entry: Mapping[str, JsonValue], root: Path, *, model_id: str | None = None,
    ) -> Self:
        """Build a case from one ``cases`` entry of a cohort run rooted at ``root``.

        The cohort worker already validated each successful case and recorded an
        invalid one as ``outputs_error``, so validation here never raises for a
        job that ``Jobs`` accepted; such cases keep empty outputs and artifacts.
        """
        index = cast(int, entry["index"])
        error = cast("WorkerError | None", entry.get("error"))
        outputs_error = cast("str | None", entry.get("outputs_error"))
        result = entry.get("result")
        paths: dict[str, str] = {}
        artifacts: dict[str, Artifact] = {}
        details: JsonValue = None
        if isinstance(result, dict):
            details = result.get("details")
            if entry["ok"] is True and outputs_error is None:
                paths, artifacts = validate_outputs(result)
        return cls(
            index, entry["ok"] is True, paths, artifacts, details, error, outputs_error, result,
            root, cast(dict[str, float], entry.get("stage_seconds", {})),
            cast(str | None, entry.get("case_id")), model_id,
        )


@dataclass(frozen=True)
class RunResult:
    """A completed model run: its output files by role and the full job record.

    ``outputs`` maps each role to the path the provider wrote and ``artifacts``
    maps the same roles to what each file holds (kind, coordinate space, labels).
    ``details`` is the provider result's ``details`` value, or None when absent.
    ``cases`` holds a cohort's per-case ``CaseResult`` entries in input order and
    is empty for an ordinary run; a cohort has no top-level ``outputs``.
    ``result`` is the whole provider result, for fields beyond those. ``job`` is
    the final job payload with ``log_tail``, memory metrics and ``outputs_error``.
    ``root`` is the run's root, which relative ``outputs`` paths resolve against.

    A run whose provider reported invalid output metadata still completes: the job
    carries ``outputs_error``, ``outputs`` and ``artifacts`` are empty, and the
    unchecked values stay in ``result`` and ``job``.
    """

    outputs: dict[str, str]
    artifacts: dict[str, Artifact]
    details: JsonValue
    cases: list[CaseResult]
    result: JsonValue
    job: JobPayload
    root: Path

    @property
    def stage_seconds(self) -> dict[str, float]:
        """Seconds spent in each measured provider stage."""
        return self.job.get("stage_seconds", {})

    def summarize(
        self, role: str, *, frame: int = 0, image_path: str | Path | None = None,
    ) -> OutputSummary:
        """Summarize the output file of ``role``, a key of ``outputs``.

        Label names come from this run's ``artifacts`` entry for the role, with
        ``names_from`` set to ``outputs``; a role without artifact labels has
        unnamed labels and ``names_from`` None. See ``summarize_output`` for
        the summary itself.

        Raises:
            LookupError: ``role`` is not a key of ``outputs``; the message lists them.
            ValueError: Unsupported image or mask format.
            FileNotFoundError: The file does not exist.
            ImportError: nibabel is not installed.
        """
        path, names, source, kind = _role_output(self.outputs, self.artifacts, role)
        return _named_summary(
            path, names, source, self.root, kind, frame=frame, image_path=image_path,
        )

    def preview(
        self, role: str, image_path: str | Path | None = None, *, frame: int = 0,
        axis: outputs.PreviewAxis = "axial", slice_index: int | None = None,
        montage: int | None = None, window: outputs.PreviewWindow | None = None,
        focus_label: int | None = None, grid_overlay: bool = False,
    ) -> bytes:
        """Render the output file of ``role`` as PNG bytes, over ``image_path`` when given.

        Labels are named as in ``summarize``; a relative ``image_path`` resolves
        against ``root``. See ``preview_output`` for the rendering.

        Raises:
            LookupError: ``role`` is not a key of ``outputs``; the message lists them.
            ValueError: Unsupported image format or mismatched grids.
            FileNotFoundError: A file does not exist.
            ImportError: nibabel or Pillow is not installed.
        """
        path, names, source, kind = _role_output(self.outputs, self.artifacts, role)
        return outputs.preview_output(
            path, image_path=image_path, labels=names, names_from=source, root=self.root,
            artifact_kind=kind, frame=frame, axis=axis, slice_index=slice_index,
            montage=montage, window=window, focus_label=focus_label, grid_overlay=grid_overlay,
        )

    def export_dicom_seg(
        self,
        role: str,
        dicom_dir: str | Path,
        output_path: str | Path,
        *,
        series_uid: str | None = None,
        series_description: str | None = None,
        algorithm_type: SegmentAlgorithmType | None = None,
    ) -> ExportedDicomSeg:
        """Export the mask file of ``role`` as a bit-packed ``BINARY`` DICOM SEG file.

        Label names come from this run's ``artifacts`` entry for the role, with
        ``names_from`` set to ``outputs`` and ``algorithm_type`` defaulting to
        ``"AUTOMATIC"``. Relative paths resolve against ``root``. See
        ``export_dicom_seg`` for alignment and output rules.

        Raises:
            LookupError: ``role`` is not a key of ``outputs``; the message lists them.
            FileNotFoundError: The mask file does not exist.
            NotADirectoryError: ``dicom_dir`` is not a folder.
            FileExistsError: ``output_path`` already exists.
            ValueError: Non-mask artifact, empty mask, mismatched grids, or non-``.dcm`` target.
            ImportError: ``highdicom``, ``pydicom``, ``SimpleITK``, or ``nibabel`` is missing.
        """
        path, names, source, kind = _role_output(self.outputs, self.artifacts, role)
        return dicom_seg.export_dicom_seg(
            path,
            dicom_dir,
            output_path,
            series_uid=series_uid,
            labels=names,
            names_from=source,
            artifact_kind=kind,
            series_description=series_description,
            algorithm_name=self.job["model_id"],
            algorithm_type=algorithm_type,
            root=self.root,
        )

    @classmethod
    def from_job(cls, job: JobPayload, root: Path) -> Self:
        """Build the result of a completed job run at ``root``, checking its outputs."""
        result = job.get("result")
        paths: dict[str, str] = {}
        artifacts: dict[str, Artifact] = {}
        details: JsonValue = None
        cases: list[CaseResult] = []
        if isinstance(result, dict):
            details = result.get("details")
            entries = result.get("cases")
            if isinstance(entries, list):
                cases = [
                    CaseResult.from_entry(
                        cast(dict[str, JsonValue], entry), root, model_id=job["model_id"],
                    )
                    for entry in entries
                ]
            elif "outputs_error" not in job:
                paths, artifacts = validate_outputs(result)
        return cls(paths, artifacts, details, cases, result, job, root)


class ModelRun:
    """A model run started in the background by ``start``.

    The run owns its worker session. ``wait`` returns the completed
    ``RunResult``, or raises with the provider's error, and releases the session;
    so do ``cancel`` and ``close``. Use it as a context manager to cancel an unfinished run on exit.
    """

    def __init__(self, jobs: Jobs, job_id: str) -> None:
        """Track job ``job_id`` in ``jobs``; ``start`` creates runs."""
        self._jobs = jobs
        self.job_id = job_id

    def status(self) -> JobPayload:
        """Return the job's current state, log tail and, once finished, result or error."""
        return self._jobs.get(self.job_id).to_payload()

    def wait(self, timeout: float | None = None) -> RunResult:
        """Block until the run finishes and return its ``RunResult``.

        A cohort's ``RunResult`` carries one ``CaseResult`` per case in ``cases``.

        The run keeps going after a timeout.

        Raises:
            TimeoutError: The run is still going after ``timeout`` seconds.
            ModelRunError: The worker failed or was cancelled; it carries the
                provider's reported error, category and hint, or the exit code.
        """
        job = self._jobs.get(self.job_id, wait_seconds=timeout)
        if job.state == "running":
            raise TimeoutError(f"{job.model_id} is still running ({self.job_id})")
        payload = job.to_payload()
        self.close()
        if payload["state"] != "completed":
            raise ModelRunError(payload)
        return RunResult.from_job(payload, self._jobs.root)

    def cancel(self) -> JobPayload:
        """Stop the worker and its child processes, then release the session."""
        payload = self._jobs.cancel(self.job_id).to_payload()
        self.close()
        return payload

    def close(self) -> None:
        """Release the session; an unfinished worker is cancelled."""
        self._jobs.close()

    def __enter__(self) -> Self:
        """Return the run."""
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        """Release the session, cancelling an unfinished worker."""
        self.close()

    def _events(self, filename: str) -> Iterator[dict[str, JsonValue]]:
        """Yield provider events from the beginning until the worker exits."""
        job = self._jobs.get(self.job_id)
        # Opening in append mode also creates the stream if the worker is still loading.
        with (job.control_dir / filename).open("a+b") as stream:
            stream.seek(0)
            while True:
                finished = self._jobs.get(self.job_id).state != "running"
                position = stream.tell()
                line = stream.readline()
                if line.endswith(b"\n"):
                    yield json.loads(line)
                elif finished:
                    return
                else:
                    stream.seek(position)
                    self._jobs.get(self.job_id, wait_seconds=0.05)


class CohortRun(ModelRun):
    """A supervised cohort with per-case progress and a final ordered result."""

    def progress(self) -> Iterator[CohortProgress]:
        """Yield initial counts and an update after each newly processed case."""
        return cast(Iterator[CohortProgress], self._events("cohort.jsonl"))


class TrainingRun(ModelRun):
    """A trainer running in an isolated worker with cooperative checkpointing."""

    def request_stop(self) -> None:
        """Let the trainer finish at its next safe stopping point."""
        job = self._jobs.get(self.job_id)
        if job.state == "running":
            (job.control_dir / "stop").touch()

    def progress(self) -> Iterator[dict[str, JsonValue]]:
        """Yield provider events from the beginning until the worker exits."""
        return self._events("progress.jsonl")


def start_training(
    model_id: str, arguments: dict[str, JsonValue], *, root: str | Path | None = None,
) -> TrainingRun:
    """Start the declared trainer. The supervisor supplies progress and stop callbacks."""
    spec = registry.get_model(model_id)
    if spec.train is None:
        raise ValueError(f"{model_id} does not declare a trainer")
    trainer = registry.resolve(spec.train)
    if {"progress", "stop_requested"} & arguments.keys():
        raise ValueError("progress and stop_requested are supplied by the training supervisor")
    try:
        inspect.signature(trainer).bind(**arguments, progress=None, stop_requested=None)
    except TypeError as error:
        raise ValueError(f"Invalid training arguments for {model_id}: {error}") from error
    mlx = runtime_info()["mlx"]
    if not mlx["usable"]:
        raise RuntimeError(f"MLX is not usable: {mlx.get('reason')}. {_MLX_HINT}")
    jobs = Jobs(_root_directory(root))
    try:
        job = jobs.start(
            f"{model_id}:train", "medmlx.training:run",
            {"trainer": spec.train, "arguments": arguments}, version=spec.version,
        )
    except BaseException:
        jobs.close()
        raise
    return TrainingRun(jobs, job.job_id)


def start(
    model_id: str,
    /,
    *,
    root: str | Path | None = None,
    **arguments: JsonValue,
) -> ModelRun:
    """Start a model in a supervised worker and return without waiting.

    The keyword arguments are the runner's, for example
    ``start("mlx-segment-ct", image_path="ct.nii.gz", output_dir="segment-ct")``,
    plus optional ``series_uid`` when an image input is a multi-series DICOM
    folder; ``root`` is MedMLX's own. See ``start_run`` for paths and errors.
    """
    return start_run(model_id, arguments, root=root)


def start_run(
    model_id: str,
    arguments: dict[str, JsonValue],
    *,
    root: str | Path | None = None,
    series_uid: dicom_run.SeriesUidInput = None,
) -> ModelRun:
    """Start a model given its runner arguments as a mapping, as the CLI does.

    Relative model paths resolve against ``root`` (the current directory by
    default; ``~`` is expanded). Image arguments may point to a DICOM series
    directory; pass ``series_uid`` when a folder holds several series. Call
    ``wait`` on the result for the ``RunResult``, or ``cancel``. A name the
    runner lacks, ``root`` included, raises ``ValueError``.

    Raises:
        NotADirectoryError: ``root`` is not an existing directory.
        LookupError: ``model_id`` is not a discovered model.
        ValueError: ``arguments`` do not match the runner's signature.
        RuntimeError: MLX Metal is unusable on this host.
    """
    jobs = Jobs(_root_directory(root))
    try:
        submitted = start_model(jobs, model_id, arguments, series_uid=series_uid)
    except BaseException:
        jobs.close()
        raise
    return ModelRun(jobs, submitted["job_id"])


def start_cohort_job(
    jobs: Jobs,
    model_id: str,
    preparation: Mapping[str, JsonValue],
    cases: Sequence[Mapping[str, JsonValue]],
    *,
    batch_size: int = MAX_COHORT_BATCH_SIZE,
    checkpoint_dir: str | Path | None = None,
    resume: bool = False,
    retry_failed: bool = False,
    csv_path: str | Path | None = None,
) -> JobPayload:
    """Bind cohort preparation and check Metal before starting one cohort worker.

    Raises:
        LookupError: ``model_id`` is not a discovered model.
        ValueError: The cases or batch options are invalid, the model has no cohort loader, or
            ``preparation`` does not match the loader's signature.
        RuntimeError: MLX Metal is not usable on this host.
    """
    if not cases:
        raise ValueError("A cohort requires at least one case")
    if type(batch_size) is not int or not 1 <= batch_size <= MAX_COHORT_BATCH_SIZE:
        raise ValueError(f"batch_size must be an integer between 1 and {MAX_COHORT_BATCH_SIZE}")
    if type(resume) is not bool or type(retry_failed) is not bool:
        raise ValueError("resume and retry_failed must be booleans")
    if (resume or retry_failed) and checkpoint_dir is None:
        raise ValueError("Supply checkpoint_dir to resume or retry a cohort")
    for path in (checkpoint_dir, csv_path):
        if path is not None and not str(path).strip():
            raise ValueError("Cohort file paths must not be empty")
    ids: set[str] = set()
    for index, case in enumerate(cases):
        case_id = case.get("case_id", str(index))
        if not isinstance(case_id, str) or not case_id.strip() or case_id in ids:
            raise ValueError(f"Expected a unique nonempty string case_id at index {index}")
        ids.add(case_id)
    spec, arguments = _prepared_arguments(model_id, preparation)
    # Pre-validate per-case argument signatures before launching a worker or loading weights.
    case_sig = registry.case_signature(spec)
    case_params = None if case_sig is None else case_sig.parameters
    for index, case in enumerate(cases):
        case_args, _ = dicom_run.extract_series_uid(
            {k: v for k, v in case.items() if k != "case_id"},
            declared_params=case_params,
        )
        if case_sig is not None:
            try:
                case_sig.bind(**case_args)
            except TypeError as error:
                raise ValueError(
                    f"Invalid arguments for {model_id} case {index}: {error}"
                ) from error
    arguments["cases"] = [dict(case) for case in cases]
    arguments["model_id"] = spec.id
    arguments["version"] = spec.version
    arguments["batch_size"] = batch_size
    arguments["resume"] = resume or retry_failed
    arguments["retry_failed"] = retry_failed
    if checkpoint_dir is not None:
        arguments["output_checkpoint_dir"] = str(checkpoint_dir)
    if csv_path is not None:
        arguments["output_csv_path"] = str(csv_path)
    job = jobs.start(
        model_id, "medmlx.cohort:run", arguments,
        peak_memory_gb=spec.peak_memory_gb, version=spec.version,
    )
    return job.to_payload()


def _prepared_arguments(
    model_id: str, preparation: Mapping[str, JsonValue],
) -> tuple[registry.ModelSpec, dict[str, JsonValue]]:
    """Bind model-specific loader defaults and admit the Metal runtime before launch."""
    spec = registry.get_model(model_id)
    if spec.cohort is None:
        raise ValueError(f"{model_id} does not declare a prepared cohort adapter")
    loader = registry.resolve(spec.cohort)
    bound_preparation = registry.bound_arguments(spec, loader, preparation)
    try:
        inspect.signature(loader).bind(**bound_preparation)
    except TypeError as error:
        raise ValueError(f"Invalid preparation for {model_id}: {error}") from error
    mlx = runtime_info()["mlx"]
    if not mlx["usable"]:
        raise RuntimeError(f"MLX is not usable: {mlx.get('reason')}. {_MLX_HINT}")
    return spec, {
        "prepare": spec.cohort, "operation": registry.operation(spec),
        "preparation": bound_preparation,
    }


class ModelSession:
    """One resident worker supporting named session methods and optional idle auto-unload."""

    def __init__(
        self,
        jobs: Jobs,
        job_id: str,
        channel: Connection,
        load_seconds: float,
        *,
        model_id: str = "",
        default_method: str = "run",
        methods: Sequence[str] = ("run",),
        idle_timeout_seconds: float | None = None,
        owns_jobs: bool = True,
        on_close: Callable[[], None] | None = None,
    ) -> None:
        self._jobs = jobs
        self._job_id = job_id
        self._channel = channel
        self._lock = Lock()
        self._default_method = default_method
        self._allowed_methods = cohort.SESSION_METHODS | {default_method}
        self._idle_timeout = idle_timeout_seconds
        self._idle_timer: Timer | None = None
        self._in_flight = False
        self._owns_jobs = owns_jobs
        self._on_close = on_close
        self._notified = False
        self._closed = False
        self.model_id = model_id
        self.job_id = job_id
        self.load_seconds = load_seconds
        self.methods = tuple(methods)
        self.idle_timeout_seconds = idle_timeout_seconds
        self.closed_reason: str | None = None
        with self._lock:
            self._arm_idle_timer()

    @property
    def closed(self) -> bool:
        """Whether this session has finished unloading and releasing GPU memory."""
        return self._closed

    def _cancel_idle_timer(self) -> None:
        timer = self._idle_timer
        if timer is not None:
            timer.cancel()
            self._idle_timer = None

    def _arm_idle_timer(self) -> None:
        self._cancel_idle_timer()
        if self._idle_timeout is None or self._channel.closed or self._in_flight:
            return
        timer = Timer(self._idle_timeout, lambda: self._on_idle_timeout(timer))
        timer.daemon = True
        self._idle_timer = timer
        timer.start()

    def _notify_closed(self) -> None:
        callback = self._on_close
        if callback is not None and not self._notified:
            self._notified = True
            with suppress(Exception):
                callback()

    def _on_idle_timeout(self, timer: Timer) -> None:
        with self._lock:
            # A canceled callback may already be waiting for step() to release
            # the lock. Only the timer for the current idle period may unload.
            if timer is not self._idle_timer or self._in_flight or self._channel.closed:
                return
            self._idle_timer = None
            self.closed_reason = "idle timeout"
            self._channel.close()
            try:
                with suppress(Exception):
                    self._jobs.get(self._job_id, wait_seconds=None)
            finally:
                if self._owns_jobs:
                    with suppress(Exception):
                        self._jobs.close()
                self._closed = True
                self._notify_closed()

    def step(self, method: str = "run", **arguments: JsonValue) -> CaseResult:
        """Invoke one named session method on the resident model."""
        if not isinstance(cast(object, method), str) or method not in self._allowed_methods:
            allowed = ", ".join(sorted(self._allowed_methods))
            raise ValueError(f"Unsupported session method {method!r}; allowed: {allowed}")
        envelope: dict[str, JsonValue] = {
            "__medmlx_step__": True,
            "method": method,
            "arguments": dict(arguments),
        }
        packet = json.dumps(envelope, allow_nan=False).encode()
        with self._lock:
            if self._channel.closed or self._closed:
                suffix = f" ({self.closed_reason})" if self.closed_reason else ""
                raise RuntimeError(f"Model session is closed{suffix}")
            self._cancel_idle_timer()
            self._in_flight = True
            try:
                self._channel.send_bytes(packet)
                entry = json.loads(self._channel.recv_bytes())
            except (EOFError, ConnectionError) as error:
                self._channel.close()
                try:
                    job = self._jobs.get(self._job_id, wait_seconds=None)
                    raise ModelRunError(job.to_payload()) from error
                finally:
                    if self._owns_jobs:
                        self._jobs.close()
                    self._closed = True
                    self._notify_closed()
            except BaseException:
                # An interrupted exchange cannot be paired with a subsequent request.
                self._channel.close()
                if self._owns_jobs:
                    self._jobs.close()
                else:
                    with suppress(Exception):
                        self._jobs.cancel(self._job_id)
                self._closed = True
                self._notify_closed()
                raise
            finally:
                self._in_flight = False
                if not self._channel.closed:
                    self._arm_idle_timer()
            return CaseResult.from_entry(entry, self._jobs.root, model_id=self.model_id or None)

    def submit(self, **case: JsonValue) -> CaseResult:
        """Run one case. Provider errors are returned in the case and leave the model usable."""
        return self.step(self._default_method, **case)

    def close(self) -> None:
        """Finish any current submission, close the provider and wait for GPU memory release."""
        with self._lock:
            self._cancel_idle_timer()
            if self._channel.closed:
                self._closed = True
                return
            self._channel.close()
            try:
                job = self._jobs.get(self._job_id, wait_seconds=None)
                if job.state != "completed":
                    raise ModelRunError(job.to_payload())
            finally:
                if self._owns_jobs:
                    self._jobs.close()
                self._closed = True
                self._notify_closed()

    def cancel(self) -> None:
        """Stop an active submission from another thread and release the worker."""
        self._jobs.cancel(self._job_id)
        with self._lock:
            self._cancel_idle_timer()
            if not self._channel.closed:
                self._channel.close()
                if self._owns_jobs:
                    self._jobs.close()
                self._closed = True
                self._notify_closed()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def _validate_idle_timeout(idle_timeout_seconds: object) -> float | None:
    if idle_timeout_seconds is None:
        return None
    if (
        isinstance(idle_timeout_seconds, bool)
        or not isinstance(idle_timeout_seconds, int | float)
        or not math.isfinite(float(idle_timeout_seconds))
        or float(idle_timeout_seconds) <= 0
    ):
        raise ValueError("idle_timeout_seconds must be a finite positive number or None")
    return float(idle_timeout_seconds)


def open_session_in_jobs(
    jobs: Jobs,
    model_id: str,
    *,
    preparation: Mapping[str, JsonValue] | None = None,
    idle_timeout_seconds: float | None = 300.0,
    owns_jobs: bool = False,
    on_close: Callable[[], None] | None = None,
) -> ModelSession:
    """Start a resident model session inside an existing ``Jobs`` supervisor."""
    timeout = _validate_idle_timeout(idle_timeout_seconds)
    spec, arguments = _prepared_arguments(model_id, preparation or {})
    default_method = registry.operation(spec)
    parent, child = Pipe()
    job_id: str | None = None
    try:
        with child:
            arguments["channel_fd"] = child.fileno()
            arguments["model_id"] = spec.id
            job = jobs.start(
                model_id, "medmlx.cohort:serve", arguments, channel_fd=child.fileno(),
                peak_memory_gb=spec.peak_memory_gb, version=spec.version,
            )
            job_id = job.job_id
        try:
            handshake: object = json.loads(parent.recv_bytes())
        except (EOFError, ConnectionError) as error:
            failed = jobs.get(job_id, wait_seconds=None)
            raise ModelRunError(failed.to_payload()) from error
        if isinstance(handshake, dict):
            raw_handshake = cast(dict[str, object], handshake)
            load_seconds = float(cast(int | float, raw_handshake["load_seconds"]))
            raw_methods = cast(list[str], raw_handshake.get("methods", [default_method]))
            methods = tuple(raw_methods)
        else:
            load_seconds = float(cast(int | float, handshake))
            methods = (default_method,)
        return ModelSession(
            jobs,
            job_id,
            parent,
            load_seconds,
            model_id=spec.id,
            default_method=default_method,
            methods=methods,
            idle_timeout_seconds=timeout,
            owns_jobs=owns_jobs,
            on_close=on_close,
        )
    except BaseException:
        parent.close()
        if owns_jobs:
            jobs.close()
        elif job_id is not None:
            with suppress(Exception):
                jobs.cancel(job_id)
        raise


def open_session(
    model_id: str, *, preparation: Mapping[str, JsonValue] | None = None,
    root: str | Path | None = None, idle_timeout_seconds: float | None = None,
) -> ModelSession:
    """Load a cohort-capable model once and accept named steps until close or idle timeout.

    The loader runs in the supervised worker with its memory reservation. Opening waits
    for preparation. The returned session's ``load_seconds`` measures the provider loader
    and ``methods`` lists the supported session methods (such as ``run``, ``refine``,
    ``set_image``, ``add_prompt``, ``propagate``, ``chat`` and ``reset``).
    """
    _validate_idle_timeout(idle_timeout_seconds)
    jobs = Jobs(_root_directory(root))
    return open_session_in_jobs(
        jobs,
        model_id,
        preparation=preparation,
        idle_timeout_seconds=idle_timeout_seconds,
        owns_jobs=True,
    )


def start_cohort(
    model_id: str,
    *,
    preparation: Mapping[str, JsonValue] | None = None,
    cases: Sequence[Mapping[str, JsonValue]],
    batch_size: int = MAX_COHORT_BATCH_SIZE,
    checkpoint_dir: str | Path | None = None,
    resume: bool = False,
    retry_failed: bool = False,
    csv_path: str | Path | None = None,
    root: str | Path | None = None,
) -> CohortRun:
    """Run ordered batches in a single supervised worker.

    The provider must declare its ``load_model`` as ``cohort``; the loaded model
    runs each case with its ``run(**case)`` method, then
    ``close()``. ``preparation`` fixes weights and model configuration;
    each batch loads the model once and processes up to ``batch_size`` cases
    (1 to 256). A unique string ``case_id`` in a case labels its result and CSV
    row and is excluded from the provider arguments.

    Set ``checkpoint_dir`` to persist each outcome. With the same cases and
    preparation, ``resume=True`` runs unfinished cases and ``retry_failed=True``
    also retries saved failures. ``csv_path`` selects a consolidated CSV.
    Iterate ``progress()`` for counts, percent and estimated seconds remaining.
    ``wait()`` returns a ``RunResult`` whose ``cases`` are ``CaseResult`` entries
    in input order, each with ``ok``, its ``outputs`` and ``artifacts`` or its
    ``error``; ordinary case failures do not stop later cases.
    The job result also reports the number of cases that succeeded or failed
    in ``succeeded`` and ``failed``. The worker closes after the last case. Its admission claim
    covers loading through close; cancellation stops its entire process group.
    Start another cohort to select different weights or configuration.
    """
    directory = _root_directory(root)
    jobs = Jobs(directory)
    try:
        submitted = start_cohort_job(
            jobs, model_id, preparation or {}, cases, batch_size=batch_size,
            checkpoint_dir=checkpoint_dir, resume=resume, retry_failed=retry_failed,
            csv_path=csv_path,
        )
    except BaseException:
        jobs.close()
        raise
    return CohortRun(jobs, submitted["job_id"])


def run(
    model_id: str,
    /,
    *,
    root: str | Path | None = None,
    **arguments: JsonValue,
) -> RunResult:
    """Run a model synchronously in a worker; cancel its process group on interruption.

    The keyword arguments are the runner's, for example
    ``run("mlx-segment-ct", image_path="ct.nii.gz", output_dir="segment-ct")``;
    ``root`` is MedMLX's own and resolves relative paths (the current directory by
    default). Image arguments may point to a DICOM series directory; pass
    ``series_uid`` when a folder holds several series. Return the ``RunResult``
    with the outputs and artifacts by role, the provider's details and the
    completed job. A failed worker raises with its reported error instead of
    returning an apparent success.

    Raises:
        NotADirectoryError: ``root`` is not an existing directory.
        LookupError: ``model_id`` is not a discovered model.
        ValueError: The arguments do not match the runner's signature.
        RuntimeError: MLX Metal is unusable on this host.
        ModelRunError: The worker failed or was cancelled; see ``ModelRun.wait``.
    """
    with start_run(model_id, arguments, root=root) as model_run:
        return model_run.wait()

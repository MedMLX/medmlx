"""Search installed providers, rank recommendations and plan inputs."""

from __future__ import annotations

import inspect
import re
from pathlib import Path

from medmlx_core.declarations import ImageInput, InputOption
from packaging.utils import canonicalize_name

from medmlx import catalog, curation, families, inputs, memory, registry
from medmlx.dicom_cohort import plan as plan_dicom_cohort
from medmlx.dicom_run import SEGMENTING_WORKFLOWS
from medmlx.payloads import (
    CheckpointListPayload,
    CohortPlan,
    DicomSeries,
    ModelDescription,
    ModelListItem,
    ModelListPayload,
    ModelRecommendation,
    PackageListPayload,
    PartialMatch,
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
    frozenset({"spine", "spinal", "vertebra", "vertebrae", "vertebral"}),
    frozenset({"prostate", "prostatic"}),
    frozenset({"pancreas", "pancreatic"}),
    frozenset({"mri", "mr"}),
    frozenset({"histopathology", "pathology", "wsi"}),
    frozenset({"endoscopy", "endoscopic"}),
    frozenset({"aorta", "aortic"}),
    frozenset({"ventricle", "ventricles", "ventricular"}),
    frozenset({"tooth", "teeth", "dental"}),
    frozenset({"metastasis", "metastases", "metastatic", "mets"}),
    frozenset({"embolism", "embolus", "emboli"}),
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
    "glioblastoma": (frozenset({"gbm"}),),
    "adenoma": (frozenset({"tumor"}),),
    "nsclc": (frozenset({"nsclc"}), frozenset({"lung", "cancer"}), frozenset({"lung", "tumor"})),
    "glioma": (frozenset({"glioma"}), frozenset({"brain", "tumor"})),
    "diffusion": (frozenset({"diffusion"}), frozenset({"dwi"}), frozenset({"adc"})),
    # A general word accepts the specific finding, and a histology accepts a tumor model.
    **{
        word: tuple(frozenset({name}) for name in (
            "tumor", "cancer", "neoplasm", "carcinoma", "metastasis", "polyp", "nodule",
            "infarct", "hyperintensity", "sclerosis",
        ))
        for word in ("lesion", "lesions")
    },
    **{
        word: (frozenset({word}), frozenset({"tumor"}), frozenset({"cancer"}),
               frozenset({"neoplasm"}))
        for word in (
            "tumor", "tumors", "cancer", "carcinoma", "adenocarcinoma", "sarcoma", "lymphoma",
            "melanoma", "malignancy", "neoplasm", "mass", "masses", "metastasis", "metastases",
            "metastatic", "mets",
        )
    },
}
_ABBREVIATIONS = frozenset({"gbm", "hcc", "nsclc", "pdac"})
# Findings that occur in one organ, so a model for the finding covers the organ too.
_FINDING_ORGANS: dict[str, str] = {
    "gbm": "brain", "glioblastoma": "brain", "glioma": "brain", "meningioma": "brain",
    "stroke": "brain", "hcc": "liver", "pdac": "pancreas", "nsclc": "lung",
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
    "show", "that", "the", "to", "total", "two", "use", "volume", "volumes", "want", "which",
    "whole", "with", "3d", "2d", "analysis", "at", "between", "by", "compare", "follow", "up",
    "about", "create", "get", "give", "how", "is", "it", "make", "patient", "patients", "please",
    "tell", "this", "what", "write",
})
# Words for a part of the body mapped to that part. None covers the whole body.
_REGIONS: dict[str, str | None] = {
    "abdomen": "abdomen", "abdominal": "abdomen",
    "chest": "chest", "thoracic": "chest", "thorax": "chest",
    "head": "head", "intracranial": "head", "neck": "neck",
    "pelvic": "pelvis", "pelvis": "pelvis",
    "arm": "limb", "calf": "limb", "leg": "limb", "limb": "limb", "thigh": "limb",
    "body": None, "torso": None, "trunk": None,
}
_REGION_MODIFIERS = frozenset(_REGIONS)
_MEASUREMENT_TERMS = frozenset({
    "burden", "diameter", "diameters", "measure", "measurement", "measurements", "measures",
    "quantification", "quantify", "size", "sizes", "volume", "volumes", "volumetric",
    "volumetry",
})
# Words that ask how something changed. "Compare" and "change" also describe other requests
# ("compare left and right kidney volumes", "white matter changes"), so they need a second cue.
_FOLLOWUP_TERMS = frozenset({
    "followup", "grew", "growing", "grown", "growth", "longitudinal", "progressed", "progression",
    "regressed", "regression", "shrank", "shrinking", "shrunk",
})
_CHANGE_TERMS = frozenset({"change", "changed", "changes"})
_CHANGE_CUES = _MEASUREMENT_TERMS | {"baseline", "between", "over", "prior", "since", "time", "two"}
_COMPARE_TERMS = frozenset({"compare", "compared", "comparing", "comparison"})
_TWO_TIMES = frozenset({
    "baseline", "over", "previous", "prior", "since", "time", "timepoints", "two", "visits",
})
_COMPARE_CUES = _TWO_TIMES - {"two"} | {
    "cts", "examinations", "exams", "mris", "scans", "studies",
}
# Declarations also say "volume" for an image, so that word alone is not a measurement.
_REPORTS_MEASUREMENTS = re.compile(r"\b(?:measure|volumetry|regional volumes)\b", re.IGNORECASE)
# The acquisition, the timing and the kind of result asked for. They rank models that already
# cover the anatomy and findings, and never qualify or exclude one themselves.
_CONTEXT_TERMS = frozenset({
    "3t", "7t", "acute", "angiogram", "angiography", "arterial", "axial", "baseline", "change",
    "changes", "chronic", "cine", "coronal", "contrast", "dce", "delayed", "diffusion", "dynamic",
    "early", "ejection", "enhanced", "enhancing", "excretory", "fdg", "flair", "followup",
    "fraction", "late", "level", "mask", "noncontrast", "phase", "phases", "plain", "portal",
    "post", "postcontrast", "pre", "precontrast", "sagittal", "score", "sequence", "sequences",
    "single", "swi", "t1", "t1ce", "t1gd", "t1w", "t2", "t2w", "time", "unenhanced", "venous",
    "weighted",
})
# Label words too general to name what a request is about.
_GENERIC_LABEL_WORDS = frozenset({
    "and", "area", "avid", "background", "common", "compartment", "component", "deprecated",
    "empty", "exterior", "first", "fourth", "gross", "long", "no", "non", "of", "or", "other",
    "part", "primaries", "primary", "process", "proper", "second", "segment", "short",
    "structure", "surrounding", "system", "third", "tissue", "tools", "transition", "whole",
    "zone",
})
# Anatomy and findings that a request can name and no declared label may contain. A model that
# does not mention one of them does not serve the request.
_FINDING_TERMS = frozenset({
    "abscess", "alzheimer", "aneurysm", "ankle", "appendicitis", "appendix", "ascites",
    "atelectasis",
    "atrophy", "calcification", "calcified", "calcium", "cirrhosis", "composition", "consolidation",
    "dementia", "demyelination", "dissection", "elbow", "embolism", "embolus", "emphysema", "fat",
    "fetal", "fibrosis", "fracture", "glaucoma", "hernia", "hydronephrosis", "knee", "ligament",
    "lymph", "macular", "meniscus", "node", "osteoporosis", "ovarian", "ovary", "placenta",
    "plaque", "pneumonia", "pneumothorax", "retina", "retinal", "sclerosis", "scoliosis",
    "shoulder", "steatosis", "stenosis", "stone", "subcutaneous", "tendon", "testis", "thrombosis",
    "thrombus", "visceral", "wrist",
})
# Endings of disease names that no list needs to hold, such as "gallstone" or "diverticulitis".
_DISEASE_NAME = re.compile(
    r"\w{2,}(?:oma|omata|itis|iasis|osis|oses|megaly|ectasis|stone|lith|plasia|cele)"
)
_NOT_DISEASES = frozenset({"diagnosis", "diagnoses", "prognosis", "prognoses"})
# Findings that a label states together with the organ they are in.
_LOCATED_FINDINGS = frozenset({
    word for term in ("tumor", "nodule", "cyst", "bleed", "metastasis")
    for word in _SYNONYMS[term]
} | {"polyp", "hcc", "pdac", "nsclc"} | {
    word for word, phrases in _PHRASE_SYNONYMS.items() if frozenset({"tumor"}) in phrases
})
# Organs with the part of the body they are in. None occurs in several parts.
_ORGANS: dict[str, str | None] = {
    word: region for region, organs in {
        "abdomen": ("adrenal", "colon", "duodenum", "gallbladder", "kidney", "liver", "pancreas",
                    "spleen", "stomach"),
        "chest": ("breast", "heart", "lung", "myocardial", "myocardium", "rib", "trachea"),
        "head": ("brain", "tooth"),
        "neck": ("thyroid",),
        "pelvis": ("bladder", "cervix", "ovary", "prostate", "rectum", "uterus"),
        None: ("aorta", "bone", "esophagus", "muscle", "skin", "spine", "vessel"),
    }.items() for organ in organs for word in _SYNONYMS.get(organ, {organ})
}
# "Stroke lesion" and "white matter lesion" name no tumor.
_NOT_TUMOR = re.compile(
    r"\b(stroke|matter|ischemic|infarct|hemorrhagic|sclerosis)[ _-]lesions?\b", re.IGNORECASE
)
# Models for these tasks take any anatomy unless their description names a region.
_ANY_ANATOMY_TASKS = frozenset({"correspondence", "feature-extraction", "report-generation"})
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
# Sequence names that only MRI has. They stand in for the modality when a goal names none.
_MRI_SEQUENCES = frozenset({"dwi", "flair", "swi", "t1ce", "t1gd", "t1w", "t2w"})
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


def _singular(word: str) -> str:
    """Drop a plural ending so "arteries" and "fractures" match singular label names."""
    if word in _SYNONYMS or word in _PHRASE_SYNONYMS or word in _FINDING_TERMS or len(word) < 4:
        return word
    if word.endswith("ies"):
        return f"{word[:-3]}y"
    # "Stenoses" becomes "stenosis", and "doses" stays regular.
    if word.endswith("oses") and len(word) > 6:
        return f"{word[:-2]}is"
    if word.endswith(("ches", "shes", "sses", "xes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith(("is", "os", "ss", "us", "atlas", "bias")):
        return word[:-1]
    return word


def _singular_words(text: str) -> set[str]:
    return {_singular(word) for word in _words(text)}


def _described_words(text: str) -> set[str]:
    """Return singular words, without "lesion" where it means a stroke or similar finding."""
    return _singular_words(_NOT_TUMOR.sub(r"\1", text))


def _names_disease(word: str) -> bool:
    return word not in _NOT_DISEASES and _DISEASE_NAME.fullmatch(word) is not None


def _mentions(words: set[str], term: str, organs: set[str]) -> bool:
    """Whether a label or description covers a term in the organs that the request names.

    A kidney cyst does not serve a request for pancreatic cysts, nor a myocardial infarction
    one for stroke.
    """
    if not _satisfies_token(words, term):
        return False
    if term in _FINDING_ORGANS:
        organs = {_FINDING_ORGANS[term]}
    elif term not in _LOCATED_FINDINGS:
        return True
    return not (organs and words & _ORGANS.keys()) or any(
        _satisfies_token(words, organ) for organ in organs
    )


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
    trainable: bool | None = None,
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


def _asks_for_change(goal_words: set[str]) -> bool:
    """Tell whether a goal compares scans of one patient over time."""
    return bool(
        goal_words & _FOLLOWUP_TERMS
        or {"follow", "up"} <= goal_words
        or (goal_words & _CHANGE_TERMS and goal_words & _CHANGE_CUES)
        or (
            goal_words & _COMPARE_TERMS and goal_words & _COMPARE_CUES
            # "Compare the left and right kidney on these scans" is about one time.
            and (not {"left", "right"} <= goal_words or goal_words & _TWO_TIMES)
        )
    )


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

    A recommended model mentions every anatomy and finding the goal names, in its labels
    or its description. Contrast phase, sequence and body region only affect the order.
    Registration, feature extraction and report models take any anatomy when the goal asks
    for their task. A goal about change over time ranks ``compare-scans`` first when some
    model segments the anatomy. When no model qualifies, ``recommendations`` is empty,
    ``uncovered_terms`` names what no candidate mentions, and ``partial_matches`` lists
    the closest models with the ``missing_terms`` of each. ``unmatched_terms`` of a
    recommendation are the other goal words its declaration does not mention.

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
    if not hinted_modalities and goal_words & _MRI_SEQUENCES:
        hinted_modalities = {_MODALITY_HINTS["mri"]}
    clinical_terms = {
        _singular(w) for w in goal_words
        if w not in _GOAL_STOPWORDS and w not in _MEASUREMENT_TERMS
        and (w not in _TASK_HINTS or w in {"report", "reports", "radiomics"})
        and (w not in _MODALITY_HINTS or w in _SPECIALIST_MODALITY_TERMS)
    }
    if {"left", "right"} <= clinical_terms:
        # Both sides together are the whole organ, which a label need not split.
        clinical_terms -= {"left", "right"}
    if {"radiomics", "mask"} <= goal_words:
        clinical_terms.add("mask")
    search_terms = (
        clinical_terms or {w for w in goal_words if w not in _GOAL_STOPWORDS} or goal_words
    )
    wants_measurement = bool(goal_words & _MEASUREMENT_TERMS)
    wants_change = _asks_for_change(goal_words)
    goal_regions = {_REGIONS[w] for w in search_terms if w in _REGIONS} - {None}
    if {"head", "neck"} <= goal_regions:
        # "Head and neck" does not mean the brain.
        goal_regions.discard("head")

    def _term_weight(term: str) -> float:
        if term in _REGION_MODIFIERS or term in _CONTEXT_TERMS:
            return 0.4
        if term in _SPECIALIST_MODALITY_TERMS:
            return 1.8
        if term in _ABBREVIATIONS:
            return 2.0
        return 1.0

    total_term_weight = sum(_term_weight(t) for t in search_terms) or 1.0

    discovery = registry.discover()
    known_terms = _FINDING_TERMS | _SYNONYMS.keys() | _PHRASE_SYNONYMS.keys() | {
        word for spec in discovery.models.values() for _, name in spec.labels
        for word in _singular_words(name) if not word.isdigit()
    } - _GENERIC_LABEL_WORDS
    known_terms |= {term for term in search_terms if _names_disease(term)}
    # A word that no model or list knows may be filler, so it is reported and not required.
    required_terms = {
        t for t in search_terms & known_terms
        if t not in _CONTEXT_TERMS | _REGION_MODIFIERS | _SPECIALIST_MODALITY_TERMS
    }
    organs = required_terms & _ORGANS.keys()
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

    ranked: dict[str, tuple[float, ModelRecommendation]] = {}
    partial: list[tuple[int, str, PartialMatch]] = []
    mentioned: set[str] = set()
    for spec in discovery.models.values():
        if task is not None and spec.task != task:
            continue
        if task is None and spec.task == "generation" and not want_generation:
            continue
        if spec.effective_species() not in target_species:
            continue
        if spec.id in curation.COMPARISON_MODELS and not wants_change and task is None:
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

        meta_text = f"{spec.id} {spec.label} {spec.task} {spec.package or ''} {spec.summary or ''}"
        meta_words_raw = _words(meta_text)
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

        all_label_words = {
            word for _, label_name in spec.labels for word in _singular_words(label_name)
        }
        atlas_terms: set[str] = set()
        if len(all_label_words & _ABDOMINAL_ANATOMY_MARKERS) >= 3:
            atlas_terms.update({"abdominal", "abdomen", "organ", "organs"})
        if len(all_label_words & _VISCERAL_ORGAN_MARKERS) >= 3:
            atlas_terms.update({"organ", "organs"})
        # An ID can also name the dataset or the primary tumor, as "brain-mets-lung" does.
        described = _described_words(f"{spec.label} {spec.task} {spec.summary or ''}")
        meta_words = _described_words(meta_text) | atlas_terms
        if described & _ORGANS.keys():
            meta_words -= _ORGANS.keys() - described
        id_label_words = _singular_words(f"{spec.id} {spec.label}")
        hit_terms = [t for t in search_terms if _mentions(meta_words, t, organs)]
        matched_labels: dict[str, str] = {}
        label_hits: set[str] = set()
        places = {_ORGANS[word] for word in meta_words & _ORGANS.keys()} | {
            _ORGANS[_FINDING_ORGANS[word]] for word in meta_words & _FINDING_ORGANS.keys()
        }
        regions = {_REGIONS[word] for word in described & _REGIONS.keys()}
        for value, name in spec.labels:
            name_words = _described_words(name)
            here = {_ORGANS[word] for word in name_words & _ORGANS.keys()} - {None}
            if goal_regions and not organs and here and not here & goal_regions:
                # A lung tumor does not answer "tumors on pelvic MRI".
                continue
            # "T1" in a request is a sequence. In a label it is a vertebra.
            matched_here = [
                t for t in search_terms - _CONTEXT_TERMS if _mentions(name_words, t, organs)
            ]
            if matched_here:
                label_hits.update(matched_here)
                places |= {_ORGANS[word] for word in name_words & _ORGANS.keys()}
                if all(_satisfies_token(name_words, t) for t in (required_terms or search_terms)):
                    matched_labels[str(value)] = name
        covered = set(hit_terms) | label_hits
        if {"whole", "body"} <= meta_words and covered:
            covered |= {t for t in search_terms if t in _REGIONS}
        covered |= {
            organ for finding in covered & _FINDING_ORGANS.keys()
            for organ in search_terms & _SYNONYMS[_FINDING_ORGANS[finding]]
        }
        mentioned |= covered
        # Another model finds the anatomy for a comparison, which is checked below.
        compares = wants_change and spec.id in curation.COMPARISON_MODELS
        if not covered and not compares and (
            spec.task not in hinted_tasks or (clinical_terms and not registration)
        ):
            continue
        places = (places | regions) - {None}
        if (
            required_terms and goal_regions and not organs and places and None not in regions
            and not places & goal_regions and spec.id not in SEGMENTING_WORKFLOWS
        ):
            # A liver tumor model does not serve "head and neck cancer".
            continue
        missing = required_terms - covered
        if spec.task in hinted_tasks & _ANY_ANATOMY_TASKS:
            if goal_regions and regions and None not in regions and not goal_regions & regions:
                continue
        elif missing and not compares:
            if missing < required_terms and spec.id not in SEGMENTING_WORKFLOWS:
                partial.append((len(missing), spec.id, {
                    "id": spec.id, "label": spec.label, "missing_terms": sorted(missing),
                }))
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
                    for word in _singular_words(name))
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
        if wants_measurement and _REPORTS_MEASUREMENTS.search(f"{spec.label} {spec.summary}"):
            # More than an exact label and a described modality add up to for a segmentation model.
            score += 60.0
            reasons.append("reports measurements")
        if compares:
            score += 80.0
            reasons.append("compares two scans")
        if covered_modalities:
            score += 18.0 * len(covered_modalities) / len(hinted_modalities)
            reasons.append("matches modality")
            # A model described for the modality precedes one that merely accepts it.
            if any(meta_words_raw & inputs.MODALITY_SYNONYMS[m] for m in covered_modalities):
                score += 3.0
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
            "unmatched_terms": sorted(search_terms - covered),
            "peak_memory_gb": mem_check["effective_peak_memory_gb"],
            "fits_memory": model_fits,
            "weights_cached": is_cached,
            "cohort_supported": spec.cohort is not None,
            "trainable": spec.train is not None,
            "species": spec.effective_species(),
        }
        if (superseded_by := spec.effective_superseded_by()) is not None:
            rec["superseded_by"] = superseded_by
        if dicom_plans is not None:
            rec["dicom_matches"] = dicom_plans
        ranked[spec.id] = (score, rec)

    # A comparison or measurement can only use what an installed model segments.
    if required_terms and not any(
        row["task"] == "segmentation" for _, row in ranked.values()
    ):
        for model_id in SEGMENTING_WORKFLOWS & ranked.keys():
            del ranked[model_id]

    def _rank(model_id: str) -> tuple[float, bool, str]:
        """Place a superseded model after its replacement when both qualify."""
        score, rec = ranked[model_id]
        replacement = ranked.get(rec.get("superseded_by", ""))
        if replacement is None:
            return -score, False, model_id
        return -min(score, replacement[0]), True, model_id

    top = [ranked[model_id][1] for model_id in sorted(ranked, key=_rank)[:limit]]
    result: RecommendationPayload = {
        "goal": goal,
        "recommendations": top,
        "total_matches": len(ranked),
        "available_memory_gb": available_gb,
        "discovery_errors": discovery.errors,
        "discovery_warnings": discovery.warnings,
    }
    if not ranked:
        partial.sort(key=lambda item: item[:2])
        result["uncovered_terms"] = sorted((required_terms or search_terms) - mentioned)
        result["partial_matches"] = [match for _, _, match in partial[:limit]]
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

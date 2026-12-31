"""Shared actions for Python, command-line and MCP clients.

Model arguments and results retain each provider's declared units and geometry.
The orchestration layer does not resample images or select a substitute backend.
"""

from medmlx.arguments import text_arguments
from medmlx.case_list import list_cases
from medmlx.cohort_qc import qc_cohort
from medmlx.diagnostics import doctor
from medmlx.dicom_cohort import plan as plan_dicom_cohort
from medmlx.discovery import (
    describe_model,
    discover_cohort,
    list_checkpoints,
    list_models,
    list_packages,
    prepare_cohort,
    recommend_models,
)
from medmlx.evaluation import evaluate_cohort
from medmlx.execution import (
    CohortRun,
    ModelRun,
    TrainingRun,
    run,
    start,
    start_cohort,
    start_cohort_job,
    start_model,
    start_run,
    start_setup,
    start_training,
)
from medmlx.probe import runtime_info
from medmlx.results import (
    CaseResult,
    ModelRunError,
    RunResult,
    export_dicom_seg,
    export_job_dicom_seg,
    preview_job_output_with_summary,
    preview_output,
    preview_with_summary,
    summarize_job_output,
    summarize_output,
)
from medmlx.sessions import ModelSession, open_session, open_session_in_jobs
from medmlx.setup import DownloadProgress, list_setup_plans, setup_all, setup_model, setup_plan
from medmlx.validation import (
    check_run,
    check_run_arguments,
    memory_status,
    model_readiness,
    nifti_shape,
    paths_outside,
)

__all__ = [
    "CaseResult",
    "CohortRun",
    "DownloadProgress",
    "ModelRun",
    "ModelRunError",
    "ModelSession",
    "RunResult",
    "TrainingRun",
    "check_run",
    "check_run_arguments",
    "describe_model",
    "discover_cohort",
    "doctor",
    "evaluate_cohort",
    "export_dicom_seg",
    "export_job_dicom_seg",
    "list_cases",
    "list_checkpoints",
    "list_models",
    "list_packages",
    "list_setup_plans",
    "memory_status",
    "model_readiness",
    "nifti_shape",
    "open_session",
    "open_session_in_jobs",
    "paths_outside",
    "plan_dicom_cohort",
    "prepare_cohort",
    "preview_job_output_with_summary",
    "preview_output",
    "preview_with_summary",
    "qc_cohort",
    "recommend_models",
    "run",
    "runtime_info",
    "setup_all",
    "setup_model",
    "setup_plan",
    "start",
    "start_cohort",
    "start_cohort_job",
    "start_model",
    "start_run",
    "start_setup",
    "start_training",
    "summarize_job_output",
    "summarize_output",
    "text_arguments",
]

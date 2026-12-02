"""Evaluation metrics, fixed-candidate ranking evaluator, slice analysis, and case studies."""

from src.eval.evaluator import (
    CandidateEvalOutput,
    evaluate_candidates,
    extract_case_studies,
)
from src.eval.metrics import bootstrap_ci_difference

__all__ = [
    "CandidateEvalOutput",
    "evaluate_candidates",
    "extract_case_studies",
    "bootstrap_ci_difference",
]

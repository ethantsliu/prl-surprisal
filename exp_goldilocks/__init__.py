"""Experiment #3: Goldilocks Surprisal-Gated Mid-Training (CPT) on Tinker."""

from exp_goldilocks.data import CPTDocument, DatasetBundle, answers_match, extract_boxed_answer

__all__ = [
    "CPTDocument",
    "DatasetBundle",
    "answers_match",
    "extract_boxed_answer",
]

"""Synthetic CanvasAgent scene generation and constraint checking."""

from .constraints import ConstraintResult, evaluate_constraints
from .scene_generator import generate_split_records, record_to_instruction

__all__ = [
    "ConstraintResult",
    "evaluate_constraints",
    "generate_split_records",
    "record_to_instruction",
]

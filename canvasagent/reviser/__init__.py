"""Constraint-guided edit generation, scoring, and agent control."""

from .candidates import RevisionCandidate, enumerate_candidates
from .features import ACTION_FEATURE_DIM, CONTEXT_FEATURE_DIM, encode_candidate
from .model import RevisionPolicy, RevisionPolicyConfig

__all__ = [
    "ACTION_FEATURE_DIM",
    "CONTEXT_FEATURE_DIM",
    "RevisionCandidate",
    "RevisionPolicy",
    "RevisionPolicyConfig",
    "encode_candidate",
    "enumerate_candidates",
]

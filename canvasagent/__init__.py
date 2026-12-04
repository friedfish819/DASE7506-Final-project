"""CanvasAgent shared contracts and deterministic drawing primitives."""

from .schema import (
    SCHEMA_VERSION,
    AgentState,
    ContractError,
    EditAction,
    GeneratorOutput,
    Program,
    ReviserOutput,
    VerifierOutput,
)
from .validation import (
    validate_generator_consistency,
    validate_verifier_references,
)

__all__ = [
    "SCHEMA_VERSION",
    "AgentState",
    "ContractError",
    "EditAction",
    "GeneratorOutput",
    "Program",
    "ReviserOutput",
    "VerifierOutput",
    "validate_generator_consistency",
    "validate_verifier_references",
]

__version__ = "0.4.0"

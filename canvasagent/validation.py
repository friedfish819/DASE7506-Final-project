"""Cross-component checks that cannot live inside one isolated JSON object."""

from __future__ import annotations

from canvasagent.dsl.parser import parse_tokens
from canvasagent.dsl.tokenizer import tokenize_program
from canvasagent.schema import (
    ContractError,
    GeneratorOutput,
    Program,
    VerifierOutput,
)


def validate_generator_consistency(output: GeneratorOutput) -> None:
    """Check that generator tokens and AST agree with the canonical parser."""

    parsed = parse_tokens(output.tokens)
    if output.valid:
        if not parsed.valid or parsed.program is None:
            raise ContractError(
                "valid generator tokens do not parse: " + "; ".join(parsed.errors)
            )
        if parsed.program != output.ast:
            raise ContractError("generator tokens and AST describe different programs")
        canonical = tokenize_program(parsed.program)
        if canonical != output.tokens:
            raise ContractError("generator tokens are not in canonical order")
    else:
        if parsed.valid:
            raise ContractError("invalid generator output has valid tokens")


def validate_verifier_references(
    output: VerifierOutput,
    program: Program,
) -> None:
    """Check that verifier evidence references objects/relations in the AST."""

    object_ids = {obj.id for obj in program.objects}
    relation_ids = {connection.id for connection in program.connections}
    for check in output.constraints:
        unknown_objects = set(check.object_ids) - object_ids
        if unknown_objects:
            raise ContractError(
                f"constraint {check.constraint_id} references unknown objects: "
                + ", ".join(sorted(unknown_objects))
            )
        unknown_relations = set(check.relation_ids) - relation_ids
        if unknown_relations:
            raise ContractError(
                f"constraint {check.constraint_id} references unknown relations: "
                + ", ".join(sorted(unknown_relations))
            )

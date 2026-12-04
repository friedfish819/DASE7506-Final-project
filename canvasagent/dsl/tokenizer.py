"""Deterministic AST-to-DSL token serialization."""

from __future__ import annotations

from canvasagent.schema import Program

from .constants import ADD, BOS, CONNECT, EOS


def tokenize_program(program: Program) -> tuple[str, ...]:
    """Serialize a canonical AST into the generator vocabulary.

    The token stream normalizes edits into a final object list followed by a
    final connection list. Intermediate MOVE/RECOLOR operations are represented
    by their resulting AST and are not included in the token stream.
    """

    tokens: list[str] = [BOS]
    for obj in program.objects:
        tokens.extend(
            [
                ADD,
                obj.shape.value,
                obj.color.value,
                str(obj.x),
                str(obj.y),
                str(obj.size),
            ]
        )
    object_index = {obj.id: index for index, obj in enumerate(program.objects)}
    for connection in program.connections:
        tokens.extend(
            [
                CONNECT,
                str(object_index[connection.source_id]),
                str(object_index[connection.target_id]),
                connection.color.value,
                connection.style.value,
            ]
        )
    tokens.append(EOS)
    return tuple(tokens)

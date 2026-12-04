"""Strict parser for the canonical CanvasAgent token stream."""

from __future__ import annotations

from dataclasses import dataclass

from canvasagent.schema import (
    CanvasSpec,
    Connection,
    ConnectionStyle,
    Color,
    ContractError,
    GameObject,
    Program,
    Shape,
)

from .constants import (
    ADD,
    BOS,
    CONNECT,
    CONNECTION_COLORS,
    CONNECTION_STYLES,
    EOS,
    MAX_CONNECTIONS,
    MAX_OBJECTS,
    OBJECT_COLORS,
    SHAPES,
)

COORDINATE_TOKENS = {str(value) for value in range(9)}
SIZE_TOKENS = {"1", "2", "3"}
OBJECT_INDEX_TOKENS = {"0", "1", "2", "3"}


@dataclass(frozen=True)
class ParseResult:
    program: Program | None
    errors: tuple[str, ...]

    @property
    def valid(self) -> bool:
        return self.program is not None and not self.errors


def _canonical_int(token: str, allowed: set[str], label: str) -> int:
    if token not in allowed:
        raise ContractError(
            f"{label} token {token!r} is not in the canonical vocabulary"
        )
    return int(token)


def parse_tokens(tokens: list[str] | tuple[str, ...]) -> ParseResult:
    """Parse and validate a canonical token sequence.

    Grammar:
      program := BOS object+ relation* EOS
      object := ADD shape color x y size
      relation := CONNECT source_index target_index color style
    """

    values = list(tokens)
    if not values:
        return ParseResult(None, ("token stream is empty",))
    if values[0] != BOS:
        return ParseResult(None, (f"token stream must start with {BOS}",))
    if values[-1] != EOS:
        return ParseResult(None, (f"token stream must end with {EOS}",))

    body = values[1:-1]
    objects: list[GameObject] = []
    connections: list[Connection] = []
    in_relations = False
    cursor = 0

    try:
        while cursor < len(body):
            token = body[cursor]
            if token == ADD:
                if in_relations:
                    raise ContractError("ADD tokens must precede CONNECT tokens")
                if cursor + 5 >= len(body):
                    raise ContractError("truncated ADD operation")
                shape_text, color_text, x_text, y_text, size_text = body[
                    cursor + 1 : cursor + 6
                ]
                if shape_text not in SHAPES:
                    raise ContractError(f"unknown shape token {shape_text!r}")
                if color_text not in OBJECT_COLORS:
                    raise ContractError(f"unknown object color token {color_text!r}")
                if len(objects) >= MAX_OBJECTS:
                    raise ContractError(f"token stream exceeds {MAX_OBJECTS} objects")
                x = _canonical_int(x_text, COORDINATE_TOKENS, "x coordinate")
                y = _canonical_int(y_text, COORDINATE_TOKENS, "y coordinate")
                size = _canonical_int(size_text, SIZE_TOKENS, "object size")
                objects.append(
                    GameObject(
                        id=f"obj_{len(objects)}",
                        shape=Shape(shape_text),
                        color=Color(color_text),
                        x=x,
                        y=y,
                        size=size,
                    )
                )
                cursor += 6
                continue

            if token == CONNECT:
                in_relations = True
                if cursor + 4 >= len(body):
                    raise ContractError("truncated CONNECT operation")
                source_text, target_text, color_text, style_text = body[
                    cursor + 1 : cursor + 5
                ]
                if color_text not in CONNECTION_COLORS:
                    raise ContractError(
                        f"unknown connection color token {color_text!r}"
                    )
                if style_text not in CONNECTION_STYLES:
                    raise ContractError(
                        f"unknown connection style token {style_text!r}"
                    )
                if len(connections) >= MAX_CONNECTIONS:
                    raise ContractError(
                        f"token stream exceeds {MAX_CONNECTIONS} connections"
                    )
                source_index = _canonical_int(
                    source_text,
                    OBJECT_INDEX_TOKENS,
                    "CONNECT source index",
                )
                target_index = _canonical_int(
                    target_text,
                    OBJECT_INDEX_TOKENS,
                    "CONNECT target index",
                )
                if not 0 <= source_index < len(objects):
                    raise ContractError(
                        f"CONNECT source index {source_index} is out of range"
                    )
                if not 0 <= target_index < len(objects):
                    raise ContractError(
                        f"CONNECT target index {target_index} is out of range"
                    )
                connections.append(
                    Connection(
                        id=f"rel_{len(connections)}",
                        source_id=f"obj_{source_index}",
                        target_id=f"obj_{target_index}",
                        color=Color(color_text),
                        style=ConnectionStyle(style_text),
                    )
                )
                cursor += 5
                continue

            raise ContractError(f"unexpected token {token!r} at body index {cursor}")

        if not objects:
            raise ContractError("token stream must contain at least one ADD operation")

        program = Program(
            canvas=CanvasSpec(),
            objects=tuple(objects),
            connections=tuple(connections),
        )
        return ParseResult(program, ())
    except ContractError as exc:
        return ParseResult(None, (str(exc),))

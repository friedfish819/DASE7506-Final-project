"""Parser for the controlled CanvasAgent scene-description language."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from canvasagent.dsl.constants import (
    CONNECTION_COLORS,
    CONNECTION_STYLES,
    MAX_CONNECTIONS,
    MAX_OBJECTS,
    OBJECT_COLORS,
    SHAPES,
)


class InstructionParseError(ValueError):
    """Raised when a prompt cannot be converted into scene constraints."""


@dataclass(frozen=True)
class ParsedInstruction:
    instruction: str
    constraints: tuple[dict[str, Any], ...]


_COUNT = re.compile(r"exactly\s+(\d+)\s+objects?\b")
_OBJECT_IS = re.compile(
    r"object\s+(\d+)\s+is\s+a\s+([a-z]+)\s+([a-z]+)\s+"
    r"at\s+x\s*(\d+)\s*,?\s*y\s*(\d+)\s*,?\s*size\s*(\d+)"
)
_OBJECT_THE = re.compile(
    r"the\s+([a-z]+)\s+([a-z]+)\s+for\s+object\s+(\d+)\s+"
    r"is\s+at\s+x\s*(\d+)\s*,?\s*y\s*(\d+)\s*,?\s*size\s*(\d+)"
)
_OBJECT_COLON = re.compile(
    r"object\s+(\d+)\s*:\s*([a-z]+)\s+([a-z]+)\s*,\s*"
    r"x\s*(\d+)\s*,?\s*y\s*(\d+)\s*,?\s*size\s*(\d+)"
)
_RELATION = re.compile(
    r"object\s+(\d+)\s+is\s+" r"(left of|right of|above|below|near)\s+object\s+(\d+)"
)
_CONNECT_FIRST = re.compile(
    r"connect\s+object\s+(\d+)\s+to\s+object\s+(\d+)\s+"
    r"with\s+a\s+([a-z]+)\s+(arrow|line)"
)
_CONNECT_SECOND = re.compile(
    r"draw\s+a\s+([a-z]+)\s+(arrow|line)\s+from\s+object\s+(\d+)\s+"
    r"to\s+object\s+(\d+)"
)


def _object_result(
    index: int,
    color: str,
    shape: str,
    x: int,
    y: int,
    size: int,
) -> dict[str, Any]:
    if index < 1 or index > MAX_OBJECTS:
        raise InstructionParseError(
            f"object index {index} must be between 1 and {MAX_OBJECTS}"
        )
    if shape not in SHAPES:
        raise InstructionParseError(
            f"unknown shape {shape!r}; use one of {', '.join(SHAPES)}"
        )
    if color not in OBJECT_COLORS:
        raise InstructionParseError(
            f"unknown color {color!r}; use one of {', '.join(OBJECT_COLORS)}"
        )
    if not 0 <= x <= 8 or not 0 <= y <= 8:
        raise InstructionParseError("x and y must be between 0 and 8")
    if size not in {1, 2, 3}:
        raise InstructionParseError("size must be 1, 2 or 3")
    return {
        "index": index,
        "color": color,
        "shape": shape,
        "x": x,
        "y": y,
        "size": size,
        "id": f"obj_{index - 1}",
    }


def parse_instruction(text: str) -> ParsedInstruction:
    normalized = " ".join(text.lower().strip().split())
    if not normalized:
        raise InstructionParseError("prompt must not be empty")

    objects: dict[int, dict[str, Any]] = {}
    for match in _OBJECT_IS.finditer(normalized):
        index, color, shape, x, y, size = match.groups()
        item = _object_result(int(index), color, shape, int(x), int(y), int(size))
        if item["index"] in objects:
            raise InstructionParseError(f"object {item['index']} is described twice")
        objects[item["index"]] = item

    for match in _OBJECT_THE.finditer(normalized):
        color, shape, index, x, y, size = match.groups()
        item = _object_result(int(index), color, shape, int(x), int(y), int(size))
        if item["index"] in objects:
            raise InstructionParseError(f"object {item['index']} is described twice")
        objects[item["index"]] = item

    for match in _OBJECT_COLON.finditer(normalized):
        index, color, shape, x, y, size = match.groups()
        item = _object_result(int(index), color, shape, int(x), int(y), int(size))
        if item["index"] in objects:
            raise InstructionParseError(f"object {item['index']} is described twice")
        objects[item["index"]] = item

    if not objects:
        raise InstructionParseError(
            "no object description found; include lines such as "
            "'Object 1 is a red circle at x 2, y 4, size 1.'"
        )

    declared_indices = sorted(objects)
    expected_indices = list(range(1, len(objects) + 1))
    if declared_indices != expected_indices:
        raise InstructionParseError("object indices must start at 1 and be consecutive")

    count_match = _COUNT.search(normalized)
    if count_match is not None:
        count = int(count_match.group(1))
        if count != len(objects):
            raise InstructionParseError(
                f"prompt declares {count} objects but describes {len(objects)}"
            )
    else:
        count = len(objects)

    constraints: list[dict[str, Any]] = [
        {
            "constraint_id": f"count_{count}",
            "kind": "object_count",
            "arguments": {"equals": count},
        }
    ]
    for index in declared_indices:
        obj = objects[index]
        constraints.extend(
            [
                {
                    "constraint_id": f"shape_obj_{index - 1}",
                    "kind": "shape",
                    "arguments": {
                        "object": obj["id"],
                        "shape": obj["shape"],
                    },
                },
                {
                    "constraint_id": f"color_obj_{index - 1}",
                    "kind": "color",
                    "arguments": {
                        "object": obj["id"],
                        "color": obj["color"],
                    },
                },
                {
                    "constraint_id": f"size_obj_{index - 1}",
                    "kind": "size",
                    "arguments": {
                        "object": obj["id"],
                        "size": obj["size"],
                    },
                },
                {
                    "constraint_id": f"position_obj_{index - 1}",
                    "kind": "position",
                    "arguments": {
                        "object": obj["id"],
                        "x": obj["x"],
                        "y": obj["y"],
                    },
                },
            ]
        )

    relation_sentences = []
    seen_relations: set[tuple[int, str, int]] = set()
    for match in _RELATION.finditer(normalized):
        source, relation, target = match.groups()
        source_index = int(source)
        target_index = int(target)
        if source_index not in objects or target_index not in objects:
            raise InstructionParseError(
                "relation references an object that is not described"
            )
        relation_key = relation.replace(" ", "_")
        relation_signature = (source_index, relation_key, target_index)
        if relation_signature in seen_relations:
            raise InstructionParseError("a spatial relation is described twice")
        seen_relations.add(relation_signature)
        constraints.append(
            {
                "constraint_id": (
                    f"spatial_obj_{source_index - 1}_obj_{target_index - 1}_"
                    f"{relation_key}"
                ),
                "kind": "spatial_relation",
                "arguments": {
                    "subject": objects[source_index]["id"],
                    "object": objects[target_index]["id"],
                    "relation": relation_key,
                },
            }
        )
        relation_sentences.append(
            f"Object {source_index} is {relation} object {target_index}."
        )

    connection_items: list[tuple[int, dict[str, Any], str]] = []
    seen_connections: set[tuple[int, int, str, str]] = set()

    def add_connection(
        match_start: int,
        source_index: int,
        target_index: int,
        color: str,
        style: str,
    ) -> None:
        if source_index not in objects or target_index not in objects:
            raise InstructionParseError(
                "connection references an object that is not described"
            )
        if color not in CONNECTION_COLORS:
            raise InstructionParseError(f"unknown connection color {color!r}")
        if style not in CONNECTION_STYLES:
            raise InstructionParseError(f"unknown connection style {style!r}")
        signature = (source_index, target_index, color, style)
        if signature in seen_connections:
            raise InstructionParseError("a connection is described twice")
        if len(connection_items) >= MAX_CONNECTIONS:
            raise InstructionParseError(
                f"at most {MAX_CONNECTIONS} connections are supported"
            )
        seen_connections.add(signature)
        connection_items.append(
            (
                match_start,
                {
                    "constraint_id": (
                        f"connection_obj_{source_index - 1}_obj_{target_index - 1}_"
                        f"{color}_{style}"
                    ),
                    "kind": "connection",
                    "arguments": {
                        "source": objects[source_index]["id"],
                        "target": objects[target_index]["id"],
                        "color": color,
                        "style": style,
                    },
                },
                (
                    f"Connect object {source_index} to object {target_index} "
                    f"with a {color} {style}."
                ),
            )
        )

    for match in _CONNECT_FIRST.finditer(normalized):
        source, target, color, style = match.groups()
        source_index, target_index = int(source), int(target)
        add_connection(
            match.start(),
            source_index,
            target_index,
            color,
            style,
        )
    for match in _CONNECT_SECOND.finditer(normalized):
        color, style, source, target = match.groups()
        source_index, target_index = int(source), int(target)
        add_connection(
            match.start(),
            source_index,
            target_index,
            color,
            style,
        )

    connection_sentences = []
    for _, constraint, sentence in sorted(
        connection_items,
        key=lambda item: item[0],
    ):
        constraints.append(constraint)
        connection_sentences.append(sentence)

    object_word = "object" if count == 1 else "objects"
    sentences = [f"Draw exactly {count} {object_word} on a nine by nine grid."]
    for index in declared_indices:
        obj = objects[index]
        sentences.append(
            f"Object {index} is a {obj['color']} {obj['shape']} "
            f"at x {obj['x']}, y {obj['y']}, size {obj['size']}."
        )
    sentences.extend(relation_sentences)
    sentences.extend(connection_sentences)
    canonical = " ".join(sentences)
    return ParsedInstruction(
        instruction=canonical,
        constraints=tuple(constraints),
    )

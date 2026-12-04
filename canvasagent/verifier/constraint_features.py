"""Structured constraint encoding and coarse spatial supervision masks."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from canvasagent.schema import Program

CONSTRAINT_KIND_ORDER = (
    "object_count",
    "shape",
    "color",
    "size",
    "position",
    "spatial_relation",
    "connection",
)
SHAPE_ORDER = (None, "circle", "square", "triangle", "star")
COLOR_ORDER = (None, "red", "blue", "green", "yellow")
RELATION_ORDER = (
    None,
    "left_of",
    "right_of",
    "above",
    "below",
    "near",
)
STYLE_ORDER = (None, "arrow", "line")

CONSTRAINT_FEATURE_DIM = (
    len(CONSTRAINT_KIND_ORDER)
    + 7
    + 5
    + len(SHAPE_ORDER)
    + len(COLOR_ORDER)
    + len(COLOR_ORDER)
    + len(RELATION_ORDER)
    + len(STYLE_ORDER)
    + 5
)


def _index(value: Any, order: tuple) -> int:
    if value not in order:
        return 0
    return order.index(value)


def _one_hot(index: int, size: int) -> list[float]:
    values = [0.0] * size
    if 0 <= index < size:
        values[index] = 1.0
    return values


def _object_index(value: Any) -> int:
    if not isinstance(value, str) or not value.startswith("obj_"):
        return 0
    try:
        index = int(value.split("_", 1)[1])
    except ValueError:
        return 0
    return index + 1 if 0 <= index < 4 else 0


def constraint_to_features(
    constraint: Mapping[str, Any],
    object_lookup: Mapping[str, tuple[int, int, int]] | None = None,
) -> np.ndarray:
    kind = str(constraint["kind"])
    arguments = constraint.get("arguments", {})
    features: list[float] = []
    features.extend(
        _one_hot(_index(kind, CONSTRAINT_KIND_ORDER), len(CONSTRAINT_KIND_ORDER))
    )
    subject_id = (
        arguments.get("subject") or arguments.get("source") or arguments.get("object")
    )
    object_id = arguments.get("target") or arguments.get("object")
    features.extend(_one_hot(_object_index(subject_id), 5))
    features.extend(_one_hot(_object_index(object_id), 5))
    features.extend(
        _one_hot(_index(arguments.get("shape"), SHAPE_ORDER), len(SHAPE_ORDER))
    )
    features.extend(
        _one_hot(_index(arguments.get("color"), COLOR_ORDER), len(COLOR_ORDER))
    )
    connection_color = arguments.get("color") if kind == "connection" else None
    features.extend(
        _one_hot(
            _index(connection_color, COLOR_ORDER),
            len(COLOR_ORDER),
        )
    )
    features.extend(
        _one_hot(_index(arguments.get("relation"), RELATION_ORDER), len(RELATION_ORDER))
    )
    features.extend(
        _one_hot(_index(arguments.get("style"), STYLE_ORDER), len(STYLE_ORDER))
    )
    primary_id = (
        arguments.get("subject") or arguments.get("source") or arguments.get("object")
    )
    secondary_id = arguments.get("target")
    primary = (
        object_lookup.get(str(primary_id))
        if object_lookup is not None and isinstance(primary_id, str)
        else None
    )
    secondary = (
        object_lookup.get(str(secondary_id))
        if object_lookup is not None and isinstance(secondary_id, str)
        else None
    )
    primary_x = primary[0] if primary else int(arguments.get("x", 0))
    primary_y = primary[1] if primary else int(arguments.get("y", 0))
    primary_size = primary[2] if primary else int(arguments.get("size", 0))
    secondary_x = secondary[0] if secondary else 0
    secondary_y = secondary[1] if secondary else 0
    features.extend(
        [
            primary_x / 8.0,
            primary_y / 8.0,
            primary_size / 3.0,
            float(arguments.get("equals", 0)) / 4.0,
            1.0 if arguments.get("source") and arguments.get("target") else 0.0,
            secondary_x / 8.0,
            secondary_y / 8.0,
        ]
    )
    if len(features) != CONSTRAINT_FEATURE_DIM:
        raise AssertionError(
            f"constraint feature dimension {len(features)} != "
            f"{CONSTRAINT_FEATURE_DIM}"
        )
    return np.array(features, dtype=np.float32)


def constraints_to_feature_matrix(
    constraints: list[Mapping[str, Any]],
) -> np.ndarray:
    object_lookup: dict[str, tuple[int, int, int]] = {}
    for constraint in constraints:
        kind = str(constraint["kind"])
        arguments = constraint.get("arguments", {})
        object_id = arguments.get("object")
        if not isinstance(object_id, str):
            continue
        current = object_lookup.get(object_id, (0, 0, 0))
        if kind == "position":
            current = (
                int(arguments["x"]),
                int(arguments["y"]),
                current[2],
            )
        elif kind == "size":
            current = (current[0], current[1], int(arguments["size"]))
        object_lookup[object_id] = current
    return np.asarray(
        [
            constraint_to_features(constraint, object_lookup)
            for constraint in constraints
        ],
        dtype=np.float32,
    )


def referenced_object_ids(constraint: Mapping[str, Any]) -> tuple[str, ...]:
    arguments = constraint.get("arguments", {})
    values = [
        arguments.get("object"),
        arguments.get("subject"),
        arguments.get("source"),
        arguments.get("target"),
    ]
    seen: list[str] = []
    for value in values:
        if isinstance(value, str) and value.startswith("obj_") and value not in seen:
            seen.append(value)
    return tuple(seen)


def _line_cells(
    start: tuple[int, int],
    end: tuple[int, int],
) -> list[tuple[int, int]]:
    x0, y0 = start
    x1, y1 = end
    cells = []
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    error = dx + dy
    while True:
        cells.append((x0, y0))
        if x0 == x1 and y0 == y1:
            break
        doubled = 2 * error
        if doubled >= dy:
            error += dy
            x0 += sx
        if doubled <= dx:
            error += dx
            y0 += sy
    return cells


def constraint_localization_mask(
    constraint: Mapping[str, Any],
    program: Program,
) -> np.ndarray:
    mask = np.zeros((9, 9), dtype=np.float32)
    kind = str(constraint["kind"])
    objects = {obj.id: obj for obj in program.objects}
    ids = referenced_object_ids(constraint)

    if kind == "object_count":
        for obj in program.objects:
            mask[obj.y, obj.x] = 1.0
        return mask

    for object_id in ids:
        candidate_obj = objects.get(object_id)
        if candidate_obj is not None:
            mask[candidate_obj.y, candidate_obj.x] = 1.0
    if kind in {"spatial_relation", "connection"} and len(ids) >= 2:
        left = objects.get(ids[0])
        right = objects.get(ids[1])
        if left is not None and right is not None:
            for x, y in _line_cells((left.x, left.y), (right.x, right.y)):
                mask[y, x] = 0.6
    return mask

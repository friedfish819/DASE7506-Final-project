"""Semantic constraint checker used by data generation and generator evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from canvasagent.schema import Program


@dataclass(frozen=True)
class ConstraintResult:
    constraint_id: str
    kind: str
    satisfied: bool
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "constraint_id": self.constraint_id,
            "kind": self.kind,
            "satisfied": self.satisfied,
            "reason": self.reason,
        }


def _objects_by_id(program: Program) -> dict[str, Any]:
    return {obj.id: obj for obj in program.objects}


def _relation_is_true(
    left: Any,
    right: Any,
    relation: str,
) -> bool:
    if relation == "left_of":
        return left.x < right.x
    if relation == "right_of":
        return left.x > right.x
    if relation == "above":
        return left.y < right.y
    if relation == "below":
        return left.y > right.y
    if relation == "near":
        return abs(left.x - right.x) + abs(left.y - right.y) <= 2
    raise ValueError(f"unknown spatial relation {relation!r}")


def evaluate_constraints(
    program: Program,
    constraints: list[Mapping[str, Any]],
) -> list[ConstraintResult]:
    objects = _objects_by_id(program)
    results: list[ConstraintResult] = []

    for constraint in constraints:
        constraint_id = str(constraint["constraint_id"])
        kind = str(constraint["kind"])
        arguments = constraint.get("arguments", {})
        satisfied = False
        reason = ""

        if kind == "object_count":
            expected_count = int(arguments["equals"])
            satisfied = len(program.objects) == expected_count
            reason = f"count={len(program.objects)}, expected={expected_count}"
        elif kind in {"shape", "color", "size", "position"}:
            object_id = str(arguments["object"])
            obj = objects.get(object_id)
            if obj is None:
                reason = f"missing {object_id}"
            elif kind == "shape":
                expected_shape = str(arguments["shape"])
                satisfied = obj.shape.value == expected_shape
                reason = f"shape={obj.shape.value}, expected={expected_shape}"
            elif kind == "color":
                expected_color = str(arguments["color"])
                satisfied = obj.color.value == expected_color
                reason = f"color={obj.color.value}, expected={expected_color}"
            elif kind == "size":
                expected_size = int(arguments["size"])
                satisfied = obj.size == expected_size
                reason = f"size={obj.size}, expected={expected_size}"
            elif kind == "position":
                x = int(arguments["x"])
                y = int(arguments["y"])
                satisfied = obj.x == x and obj.y == y
                reason = f"position=({obj.x},{obj.y}), expected=({x},{y})"
        elif kind == "spatial_relation":
            subject_id = str(arguments["subject"])
            object_id = str(arguments["object"])
            relation = str(arguments["relation"])
            left = objects.get(subject_id)
            right = objects.get(object_id)
            if left is None or right is None:
                reason = f"missing relation endpoint {subject_id} or {object_id}"
            else:
                satisfied = _relation_is_true(left, right, relation)
                reason = (
                    f"{subject_id} at ({left.x},{left.y}), "
                    f"{object_id} at ({right.x},{right.y}), relation={relation}"
                )
        elif kind == "connection":
            source = str(arguments["source"])
            target = str(arguments["target"])
            color = str(arguments["color"])
            style = str(arguments["style"])
            satisfied = any(
                connection.source_id == source
                and connection.target_id == target
                and connection.color.value == color
                and connection.style.value == style
                for connection in program.connections
            )
            reason = (
                f"connection {source}->{target} {color} {style} "
                f"{'found' if satisfied else 'missing'}"
            )
        else:
            raise ValueError(f"unknown constraint kind {kind!r}")

        results.append(
            ConstraintResult(
                constraint_id=constraint_id,
                kind=kind,
                satisfied=satisfied,
                reason=reason,
            )
        )

    return results

"""Deterministic targeted perturbations for visual-verifier supervision."""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any, Mapping, Sequence

from canvasagent.data.constraints import evaluate_constraints
from canvasagent.edit import apply_edit
from canvasagent.schema import (
    Color,
    Connection,
    ConnectionStyle,
    EditAction,
    EditOp,
    GameObject,
    Program,
    Shape,
)


@dataclass(frozen=True)
class PerturbationResult:
    program: Program
    labels: tuple[bool, ...]
    changed_kind: str
    changed_object_ids: tuple[str, ...]
    changed_relation_ids: tuple[str, ...]
    false_constraint_ids: tuple[str, ...]


def _replace_object(program: Program, index: int, **changes: Any) -> Program:
    objects = list(program.objects)
    obj = objects[index]
    objects[index] = GameObject(
        id=obj.id,
        shape=changes.get("shape", obj.shape),
        color=changes.get("color", obj.color),
        x=changes.get("x", obj.x),
        y=changes.get("y", obj.y),
        size=changes.get("size", obj.size),
    )
    return Program(
        canvas=program.canvas,
        objects=tuple(objects),
        connections=program.connections,
    )


def _replace_connection(
    program: Program,
    index: int,
    **changes: Any,
) -> Program:
    connections = list(program.connections)
    connection = connections[index]
    connections[index] = Connection(
        id=connection.id,
        source_id=connection.source_id,
        target_id=connection.target_id,
        color=changes.get("color", connection.color),
        style=changes.get("style", connection.style),
    )
    return Program(
        canvas=program.canvas,
        objects=program.objects,
        connections=tuple(connections),
    )


def _free_positions(program: Program, excluded: set[tuple[int, int]] | None = None):
    occupied = {(obj.x, obj.y) for obj in program.objects}
    if excluded:
        occupied.update(excluded)
    return [(x, y) for y in range(9) for x in range(9) if (x, y) not in occupied]


def _spatial_violation(
    program: Program,
    constraint: Mapping[str, Any],
    rng: random.Random,
) -> Program | None:
    arguments = constraint["arguments"]
    subject_id = str(arguments["subject"])
    object_id = str(arguments["object"])
    relation = str(arguments["relation"])
    subject_index = int(subject_id.split("_", 1)[1])
    object_index = int(object_id.split("_", 1)[1])
    subject = program.objects[subject_index]
    other = program.objects[object_index]

    def valid(x: int, y: int) -> bool:
        if relation == "left_of":
            return x >= other.x
        if relation == "right_of":
            return x <= other.x
        if relation == "above":
            return y >= other.y
        if relation == "below":
            return y <= other.y
        if relation == "near":
            return abs(x - other.x) + abs(y - other.y) > 2
        return False

    candidates = [(x, y) for x, y in _free_positions(program) if valid(x, y)]
    if not candidates:
        return None
    x, y = rng.choice(candidates)
    return _replace_object(program, subject_index, x=x, y=y)


def _perturb_by_constraint(
    program: Program,
    constraint: Mapping[str, Any],
    rng: random.Random,
) -> tuple[Program, tuple[str, ...], tuple[str, ...]] | None:
    kind = str(constraint["kind"])
    arguments = constraint["arguments"]
    objects = program.objects

    if kind == "shape":
        object_id = str(arguments["object"])
        index = int(object_id.split("_", 1)[1])
        shape_current = objects[index].shape.value
        shape_replacement = rng.choice(
            [
                shape
                for shape in ("circle", "square", "triangle", "star")
                if shape != shape_current
            ]
        )
        return (
            _replace_object(program, index, shape=Shape(shape_replacement)),
            (object_id,),
            (),
        )
    if kind == "color":
        object_id = str(arguments["object"])
        index = int(object_id.split("_", 1)[1])
        color_current = objects[index].color.value
        color_replacement = rng.choice(
            [
                color
                for color in ("red", "blue", "green", "yellow")
                if color != color_current
            ]
        )
        return (
            _replace_object(program, index, color=Color(color_replacement)),
            (object_id,),
            (),
        )
    if kind == "size":
        object_id = str(arguments["object"])
        index = int(object_id.split("_", 1)[1])
        size_current = objects[index].size
        size_replacement = rng.choice(
            [size for size in (1, 2, 3) if size != size_current]
        )
        return (
            _replace_object(program, index, size=size_replacement),
            (object_id,),
            (),
        )
    if kind == "position":
        object_id = str(arguments["object"])
        index = int(object_id.split("_", 1)[1])
        free = _free_positions(program)
        if not free:
            return None
        x, y = rng.choice(free)
        return (
            _replace_object(program, index, x=x, y=y),
            (object_id,),
            (),
        )
    if kind == "spatial_relation":
        perturbed = _spatial_violation(program, constraint, rng)
        if perturbed is None:
            return None
        return (
            perturbed,
            (str(arguments["subject"]), str(arguments["object"])),
            (),
        )
    if kind == "object_count":
        if len(objects) >= 4:
            return None
        free = _free_positions(program)
        if not free:
            return None
        x, y = rng.choice(free)
        shape = rng.choice(("circle", "square", "triangle", "star"))
        color = rng.choice(("red", "blue", "green", "yellow"))
        action = EditAction(
            action_id="perturb_add_object",
            op=EditOp.ADD_OBJECT,
            payload={
                "shape": shape,
                "color": color,
                "x": x,
                "y": y,
                "size": rng.choice([1, 2]),
            },
        )
        return apply_edit(program, action), (f"obj_{len(objects)}",), ()
    if kind == "connection":
        source = str(arguments["source"])
        target = str(arguments["target"])
        expected_color = str(arguments["color"])
        expected_style = str(arguments["style"])
        for index, connection in enumerate(program.connections):
            if connection.source_id == source and connection.target_id == target:
                color = rng.choice(
                    [
                        candidate
                        for candidate in ("red", "blue", "green", "yellow")
                        if candidate != expected_color
                    ]
                )
                style = "line" if expected_style == "arrow" else "arrow"
                return (
                    _replace_connection(
                        program,
                        index,
                        color=Color(color),
                        style=ConnectionStyle(style),
                    ),
                    (source, target),
                    (connection.id,),
                )
        return None

    return None


def perturb_program(
    program: Program,
    constraints: Sequence[Mapping[str, Any]],
    *,
    seed: int,
) -> PerturbationResult:
    rng = random.Random(seed)
    eligible = [
        constraint
        for constraint in constraints
        if str(constraint["kind"]) not in {"connection"}
        or any(
            connection.source_id == constraint["arguments"].get("source")
            and connection.target_id == constraint["arguments"].get("target")
            for connection in program.connections
        )
    ]
    rng.shuffle(eligible)

    for constraint in eligible:
        changed = _perturb_by_constraint(program, constraint, rng)
        if changed is None:
            continue
        perturbed, object_ids, relation_ids = changed
        checked = evaluate_constraints(perturbed, list(constraints))
        labels = tuple(item.satisfied for item in checked)
        if not all(labels):
            false_ids = tuple(
                item.constraint_id for item in checked if not item.satisfied
            )
            return PerturbationResult(
                program=perturbed,
                labels=labels,
                changed_kind=str(constraint["kind"]),
                changed_object_ids=object_ids,
                changed_relation_ids=relation_ids,
                false_constraint_ids=false_ids,
            )

    # Fallback: recolor each object until at least one color constraint fails.
    for object_index, obj in enumerate(program.objects):
        replacement = "blue" if obj.color.value != "blue" else "red"
        perturbed = _replace_object(
            program,
            object_index,
            color=Color(replacement),
        )
        checked = evaluate_constraints(perturbed, list(constraints))
        labels = tuple(item.satisfied for item in checked)
        if not all(labels):
            return PerturbationResult(
                program=perturbed,
                labels=labels,
                changed_kind="color",
                changed_object_ids=(obj.id,),
                changed_relation_ids=(),
                false_constraint_ids=tuple(
                    item.constraint_id for item in checked if not item.satisfied
                ),
            )
    raise RuntimeError("could not construct a violating perturbation")

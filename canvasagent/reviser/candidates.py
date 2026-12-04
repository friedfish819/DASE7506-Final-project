"""Generate candidate edits from verifier-identified violated constraints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from canvasagent.edit import apply_edit
from canvasagent.schema import (
    Color,
    ConnectionStyle,
    EditAction,
    EditOp,
    Program,
    Shape,
    VerifierOutput,
)


@dataclass(frozen=True)
class RevisionCandidate:
    action: EditAction
    program: Program
    target_constraint_ids: tuple[str, ...]
    target_probability: float
    target_arguments: Mapping[str, Any]


def _object_specs(
    constraints: list[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    specs: dict[str, dict[str, Any]] = {}
    for constraint in constraints:
        kind = str(constraint["kind"])
        arguments = constraint["arguments"]
        object_id = arguments.get("object")
        if not isinstance(object_id, str):
            continue
        spec = specs.setdefault(object_id, {})
        if kind == "shape":
            spec["shape"] = arguments["shape"]
        elif kind == "color":
            spec["color"] = arguments["color"]
        elif kind == "size":
            spec["size"] = arguments["size"]
        elif kind == "position":
            spec["x"] = arguments["x"]
            spec["y"] = arguments["y"]
    return specs


def _free_position(program: Program) -> tuple[int, int]:
    occupied = {(obj.x, obj.y) for obj in program.objects}
    for y in range(9):
        for x in range(9):
            if (x, y) not in occupied:
                return x, y
    return 0, 0


def _actions_for_constraint(
    program: Program,
    constraint: Mapping[str, Any],
    specs: dict[str, dict[str, Any]],
) -> list[EditAction]:
    kind = str(constraint["kind"])
    arguments = constraint["arguments"]
    actions: list[EditAction] = []
    make = lambda op, payload: EditAction(
        action_id="candidate",
        op=op,
        payload=payload,
        reason_constraint_ids=(str(constraint["constraint_id"]),),
    )

    if kind == "shape":
        expected_shape = str(arguments["shape"])
        for shape in (expected_shape,) + tuple(
            value
            for value in ("circle", "square", "triangle", "star")
            if value != expected_shape
        ):
            actions.append(
                make(
                    EditOp.SET_SHAPE,
                    {
                        "object_id": arguments["object"],
                        "shape": shape,
                    },
                )
            )
    elif kind == "color":
        expected_color = str(arguments["color"])
        for color in (expected_color,) + tuple(
            value
            for value in ("red", "blue", "green", "yellow")
            if value != expected_color
        ):
            actions.append(
                make(
                    EditOp.RECOLOR,
                    {
                        "object_id": arguments["object"],
                        "color": color,
                    },
                )
            )
    elif kind == "size":
        expected_size = int(arguments["size"])
        for size in (expected_size,) + tuple(
            value for value in (1, 2, 3) if value != expected_size
        ):
            actions.append(
                make(
                    EditOp.RESIZE,
                    {
                        "object_id": arguments["object"],
                        "size": size,
                    },
                )
            )
    elif kind == "position":
        expected_position = (int(arguments["x"]), int(arguments["y"]))
        positions = [expected_position]
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            candidate_position = (
                expected_position[0] + dx,
                expected_position[1] + dy,
            )
            if (
                0 <= candidate_position[0] < 9
                and 0 <= candidate_position[1] < 9
                and candidate_position not in positions
            ):
                positions.append(candidate_position)
        for x, y in positions:
            actions.append(
                make(
                    EditOp.MOVE,
                    {
                        "object_id": arguments["object"],
                        "x": x,
                        "y": y,
                    },
                )
            )
    elif kind == "spatial_relation":
        for object_id in (arguments["subject"], arguments["object"]):
            spec = specs.get(str(object_id), {})
            if "x" in spec and "y" in spec:
                actions.append(
                    make(
                        EditOp.MOVE,
                        {
                            "object_id": object_id,
                            "x": spec["x"],
                            "y": spec["y"],
                        },
                    )
                )
    elif kind == "object_count":
        expected = int(arguments["equals"])
        if len(program.objects) < expected:
            object_id = f"obj_{len(program.objects)}"
            spec = specs.get(object_id, {})
            x, y = _free_position(program)
            actions.append(
                make(
                    EditOp.ADD_OBJECT,
                    {
                        "shape": spec.get("shape", "circle"),
                        "color": spec.get("color", "red"),
                        "x": spec.get("x", x),
                        "y": spec.get("y", y),
                        "size": spec.get("size", 1),
                    },
                )
            )
        elif len(program.objects) > expected:
            actions.append(
                make(
                    EditOp.REMOVE_OBJECT,
                    {"object_id": program.objects[-1].id},
                )
            )
    elif kind == "connection":
        source = str(arguments["source"])
        target = str(arguments["target"])
        exact = next(
            (
                connection
                for connection in program.connections
                if connection.source_id == source and connection.target_id == target
            ),
            None,
        )
        if exact is not None:
            actions.append(
                make(
                    EditOp.SET_CONNECTION,
                    {
                        "relation_id": exact.id,
                        "color": arguments["color"],
                        "style": arguments["style"],
                    },
                )
            )
            for color in ("red", "blue", "green", "yellow"):
                for style in ("arrow", "line"):
                    if color == arguments["color"] and style == arguments["style"]:
                        continue
                    actions.append(
                        make(
                            EditOp.SET_CONNECTION,
                            {
                                "relation_id": exact.id,
                                "color": color,
                                "style": style,
                            },
                        )
                    )
        elif not any(
            {connection.source_id, connection.target_id} == {source, target}
            for connection in program.connections
        ):
            actions.append(
                make(
                    EditOp.ADD_CONNECTION,
                    {
                        "source_id": source,
                        "target_id": target,
                        "color": arguments["color"],
                        "style": arguments["style"],
                    },
                )
            )
    return actions


def enumerate_candidates(
    program: Program,
    constraints: list[Mapping[str, Any]],
    verifier: VerifierOutput | None,
    *,
    threshold: float = 0.5,
    max_candidates: int = 24,
) -> list[RevisionCandidate]:
    probabilities = (
        {
            check.constraint_id: float(
                check.evidence.get("probability_satisfied", check.confidence)
                if check.evidence is not None
                else check.confidence
            )
            for check in verifier.constraints
        }
        if verifier is not None
        else {str(item["constraint_id"]): 0.5 for item in constraints}
    )
    ordered = sorted(
        constraints,
        key=lambda item: probabilities.get(
            str(item["constraint_id"]),
            threshold,
        ),
    )
    specs = _object_specs(constraints)
    candidate_pools: list[
        list[tuple[EditAction, Program, float, Mapping[str, Any]]]
    ] = []
    seen: set[str] = set()
    for constraint in ordered:
        probability = probabilities.get(
            str(constraint["constraint_id"]),
            threshold,
        )
        pool = []
        for action in _actions_for_constraint(program, constraint, specs):
            try:
                revised = apply_edit(program, action)
            except ValueError:
                continue
            key = repr(revised.to_dict())
            if key in seen or revised == program:
                continue
            seen.add(key)
            pool.append(
                (
                    action,
                    revised,
                    float(probability),
                    constraint["arguments"],
                )
            )
        if pool:
            candidate_pools.append(pool)

    selected: list[tuple[EditAction, Program, float, Mapping[str, Any], str]] = []
    while len(selected) < max_candidates:
        progressed = False
        for pool in candidate_pools:
            if not pool or len(selected) >= max_candidates:
                continue
            action, revised, probability, arguments = pool.pop(0)
            selected.append(
                (
                    action,
                    revised,
                    probability,
                    arguments,
                    str(
                        action.reason_constraint_ids[0]
                        if action.reason_constraint_ids
                        else ""
                    ),
                )
            )
            progressed = True
        if not progressed:
            break

    return [
        RevisionCandidate(
            action=EditAction(
                action_id=f"candidate_{index:03d}",
                op=action.op,
                payload=action.payload,
                reason_constraint_ids=action.reason_constraint_ids,
            ),
            program=revised,
            target_constraint_ids=(constraint_id,),
            target_probability=probability,
            target_arguments=arguments,
        )
        for index, (
            action,
            revised,
            probability,
            arguments,
            constraint_id,
        ) in enumerate(selected)
    ]

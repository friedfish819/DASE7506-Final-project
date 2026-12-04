"""Fixed-size context and candidate features for the learned reviser."""

from __future__ import annotations

from typing import Any

import numpy as np

from canvasagent.reviser.candidates import RevisionCandidate
from canvasagent.schema import EditOp, Program, VerifierOutput
from canvasagent.verifier.constraint_features import (
    COLOR_ORDER,
    CONSTRAINT_KIND_ORDER,
    SHAPE_ORDER,
    STYLE_ORDER,
)

EDIT_OPS = tuple(op.value for op in EditOp)
CONTEXT_FEATURE_DIM = 38
ACTION_FEATURE_DIM = 51


def _one_hot(value: Any, order: tuple[Any, ...]) -> list[float]:
    result = [0.0] * len(order)
    if value in order:
        result[order.index(value)] = 1.0
    return result


def _object_index(value: Any) -> int:
    if not isinstance(value, str) or not value.startswith("obj_"):
        return 0
    try:
        index = int(value.split("_", 1)[1])
    except ValueError:
        return 0
    return index + 1 if 0 <= index < 4 else 0


def encode_context(
    program: Program,
    verifier: VerifierOutput,
    *,
    threshold: float,
) -> np.ndarray:
    by_kind: dict[str, list[float]] = {kind: [] for kind in CONSTRAINT_KIND_ORDER}
    probabilities = []
    for check in verifier.constraints:
        probability = float(
            check.evidence.get("probability_satisfied", check.confidence)
            if check.evidence is not None
            else check.confidence
        )
        probabilities.append(probability)
        by_kind[check.kind.value].append(probability)
    features: list[float] = []
    for kind in CONSTRAINT_KIND_ORDER:
        values = by_kind[kind]
        if values:
            features.extend(
                [
                    float(np.mean(values)),
                    float(np.min(values)),
                    float(np.max(values)),
                    float(np.mean([value < threshold for value in values])),
                ]
            )
        else:
            features.extend([1.0, 1.0, 1.0, 0.0])
    features.extend(
        [
            float(np.mean(probabilities)),
            float(np.min(probabilities)),
            float(np.max(probabilities)),
            float(np.mean([value < threshold for value in probabilities])),
        ]
    )
    features.extend(_one_hot(len(program.objects), (1, 2, 3, 4)))
    features.extend(
        [
            len(program.objects) / 4.0,
            len(program.connections) / 6.0,
        ]
    )
    if len(features) != CONTEXT_FEATURE_DIM:
        raise AssertionError(
            f"context feature dimension {len(features)} != {CONTEXT_FEATURE_DIM}"
        )
    return np.array(features, dtype=np.float32)


def encode_candidate(
    program: Program,
    candidate: RevisionCandidate,
    verifier: VerifierOutput,
) -> np.ndarray:
    action = candidate.action
    payload = action.payload
    features = _one_hot(action.op.value, EDIT_OPS)
    target_kind = "unknown"
    target_probability = candidate.target_probability
    for check in verifier.constraints:
        if check.constraint_id in candidate.target_constraint_ids:
            target_kind = check.kind.value
            target_probability = float(
                check.evidence.get("probability_satisfied", check.confidence)
                if check.evidence is not None
                else check.confidence
            )
            break
    features.extend(_one_hot(target_kind, CONSTRAINT_KIND_ORDER))

    primary_id = (
        payload.get("object_id")
        or payload.get("source_id")
        or payload.get("relation_id")
    )
    secondary_id = payload.get("target_id")
    if action.op is EditOp.SET_CONNECTION:
        relation_id = str(payload["relation_id"])
        relation = next(
            (
                connection
                for connection in program.connections
                if connection.id == relation_id
            ),
            None,
        )
        if relation is not None:
            primary_id = relation.source_id
            secondary_id = relation.target_id
    features.extend(_one_hot(_object_index(primary_id), (0, 1, 2, 3, 4)))
    features.extend(_one_hot(_object_index(secondary_id), (0, 1, 2, 3, 4)))
    features.extend(_one_hot(payload.get("shape"), SHAPE_ORDER))
    features.extend(_one_hot(payload.get("color"), COLOR_ORDER))
    features.extend(_one_hot(payload.get("style"), STYLE_ORDER))

    dx = 0.0
    dy = 0.0
    if action.op is EditOp.MOVE:
        object_id = str(payload["object_id"])
        current = next(
            (obj for obj in program.objects if obj.id == object_id),
            None,
        )
        if current is not None:
            dx = (int(payload["x"]) - current.x) / 8.0
            dy = (int(payload["y"]) - current.y) / 8.0
    features.extend(
        [
            dx,
            dy,
            float(payload.get("x", 0)) / 8.0,
            float(payload.get("y", 0)) / 8.0,
            float(payload.get("size", 0)) / 3.0,
            target_probability,
        ]
    )
    arguments = candidate.target_arguments
    features.extend(
        [
            (
                1.0
                if "shape" not in arguments
                else float(action.payload.get("shape") == arguments["shape"])
            ),
            (
                1.0
                if "color" not in arguments
                else float(action.payload.get("color") == arguments["color"])
            ),
            (
                1.0
                if "size" not in arguments
                else float(action.payload.get("size") == arguments["size"])
            ),
            (
                1.0
                if "x" not in arguments or "y" not in arguments
                else float(
                    action.payload.get("x") == arguments["x"]
                    and action.payload.get("y") == arguments["y"]
                )
            ),
            (
                1.0
                if "style" not in arguments
                else float(action.payload.get("style") == arguments["style"])
            ),
            (
                1.0
                if "source" not in arguments or "target" not in arguments
                else float(
                    action.payload.get("source_id") == arguments["source"]
                    and action.payload.get("target_id") == arguments["target"]
                )
            ),
        ]
    )
    if len(features) != ACTION_FEATURE_DIM:
        raise AssertionError(
            f"action feature dimension {len(features)} != {ACTION_FEATURE_DIM}"
        )
    return np.array(features, dtype=np.float32)

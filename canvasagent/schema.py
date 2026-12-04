"""Versioned JSON contracts for the Phase 0 CanvasAgent interfaces.

The canonical program representation is a JSON AST. Generator token sequences
are a normalized serialization of that AST, not the source of truth used by
the renderer or the agent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence

from .dsl.constants import (
    CANVAS_HEIGHT,
    CANVAS_WIDTH,
    CONNECTION_COLORS,
    CONNECTION_STYLES,
    MAX_CONNECTIONS,
    MAX_EDIT_STEPS,
    MAX_OBJECT_SIZE,
    MAX_OBJECTS,
    MIN_OBJECT_SIZE,
    OBJECT_COLORS,
    SCHEMA_VERSION,
    SHAPES,
)


class ContractError(ValueError):
    """Raised when a JSON object violates a shared contract."""


class Shape(str, Enum):
    CIRCLE = "circle"
    SQUARE = "square"
    TRIANGLE = "triangle"
    STAR = "star"


class Color(str, Enum):
    RED = "red"
    BLUE = "blue"
    GREEN = "green"
    YELLOW = "yellow"
    WHITE = "white"


class ConnectionStyle(str, Enum):
    ARROW = "arrow"
    LINE = "line"


class ConstraintKind(str, Enum):
    OBJECT_COUNT = "object_count"
    SHAPE = "shape"
    COLOR = "color"
    SIZE = "size"
    POSITION = "position"
    SPATIAL_RELATION = "spatial_relation"
    CONNECTION = "connection"


class EditOp(str, Enum):
    MOVE = "MOVE"
    RECOLOR = "RECOLOR"
    SET_SHAPE = "SET_SHAPE"
    RESIZE = "RESIZE"
    ADD_OBJECT = "ADD_OBJECT"
    REMOVE_OBJECT = "REMOVE_OBJECT"
    ADD_CONNECTION = "ADD_CONNECTION"
    SET_CONNECTION = "SET_CONNECTION"
    REMOVE_CONNECTION = "REMOVE_CONNECTION"


class AgentStatus(str, Enum):
    RUNNING = "running"
    STOPPED = "stopped"
    SUBMITTED = "submitted"
    ERROR = "error"


def _mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{path} must be an object")
    return value


def _sequence(value: Any, path: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractError(f"{path} must be an array")
    return value


def _text(value: Any, path: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ContractError(f"{path} must be a string")
    if not allow_empty and not value.strip():
        raise ContractError(f"{path} must not be empty")
    return value


def _integer(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractError(f"{path} must be an integer")
    return value


def _number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{path} must be a number")
    return float(value)


def _boolean(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise ContractError(f"{path} must be a boolean")
    return value


def _enum(enum_type: type[Enum], value: Any, path: str) -> Any:
    if not isinstance(value, str):
        raise ContractError(f"{path} must be a string enum value")
    try:
        return enum_type(value)
    except ValueError as exc:
        allowed = ", ".join(item.value for item in enum_type)
        raise ContractError(f"{path} must be one of: {allowed}") from exc


def _check_keys(
    value: Mapping[str, Any],
    path: str,
    required: set[str],
    optional: set[str] | None = None,
) -> None:
    optional = optional or set()
    missing = sorted(required - set(value))
    unknown = sorted(set(value) - required - optional)
    if missing:
        raise ContractError(f"{path} missing required keys: {', '.join(missing)}")
    if unknown:
        raise ContractError(f"{path} has unknown keys: {', '.join(unknown)}")


def _schema_version(value: Mapping[str, Any], path: str) -> str:
    version = _text(value.get("schema_version"), f"{path}.schema_version")
    if version != SCHEMA_VERSION:
        raise ContractError(
            f"{path}.schema_version must be {SCHEMA_VERSION!r}, got {version!r}"
        )
    return version


@dataclass(frozen=True)
class CanvasSpec:
    width: int = CANVAS_WIDTH
    height: int = CANVAS_HEIGHT
    background: Color = Color.WHITE

    def __post_init__(self) -> None:
        if self.width != CANVAS_WIDTH or self.height != CANVAS_HEIGHT:
            raise ContractError(
                f"schema {SCHEMA_VERSION} requires a {CANVAS_WIDTH}x{CANVAS_HEIGHT} canvas"
            )
        if self.background is not Color.WHITE:
            raise ContractError("schema 1.0.0 requires a white background")

    @classmethod
    def from_dict(cls, value: Any, path: str = "canvas") -> "CanvasSpec":
        item = _mapping(value, path)
        _check_keys(item, path, {"width", "height", "background"})
        width = _integer(item["width"], f"{path}.width")
        height = _integer(item["height"], f"{path}.height")
        background = _enum(Color, item["background"], f"{path}.background")
        return cls(width=width, height=height, background=background)

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "background": self.background.value,
        }


@dataclass(frozen=True)
class GameObject:
    id: str
    shape: Shape
    color: Color
    x: int
    y: int
    size: int = 1

    def __post_init__(self) -> None:
        _text(self.id, "object.id")
        if self.shape.value not in SHAPES:
            raise ContractError(f"object.shape must be one of: {', '.join(SHAPES)}")
        if self.color.value not in OBJECT_COLORS:
            raise ContractError(
                f"object.color must be one of: {', '.join(OBJECT_COLORS)}"
            )
        if not 0 <= self.x < CANVAS_WIDTH:
            raise ContractError(f"object.x must be in [0, {CANVAS_WIDTH - 1}]")
        if not 0 <= self.y < CANVAS_HEIGHT:
            raise ContractError(f"object.y must be in [0, {CANVAS_HEIGHT - 1}]")
        if not MIN_OBJECT_SIZE <= self.size <= MAX_OBJECT_SIZE:
            raise ContractError(
                f"object.size must be in [{MIN_OBJECT_SIZE}, {MAX_OBJECT_SIZE}]"
            )

    @classmethod
    def from_dict(cls, value: Any, path: str = "object") -> "GameObject":
        item = _mapping(value, path)
        _check_keys(item, path, {"id", "shape", "color", "x", "y", "size"})
        return cls(
            id=_text(item["id"], f"{path}.id"),
            shape=_enum(Shape, item["shape"], f"{path}.shape"),
            color=_enum(Color, item["color"], f"{path}.color"),
            x=_integer(item["x"], f"{path}.x"),
            y=_integer(item["y"], f"{path}.y"),
            size=_integer(item["size"], f"{path}.size"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "shape": self.shape.value,
            "color": self.color.value,
            "x": self.x,
            "y": self.y,
            "size": self.size,
        }


@dataclass(frozen=True)
class Connection:
    id: str
    source_id: str
    target_id: str
    color: Color
    style: ConnectionStyle = ConnectionStyle.ARROW

    def __post_init__(self) -> None:
        _text(self.id, "connection.id")
        _text(self.source_id, "connection.source_id")
        _text(self.target_id, "connection.target_id")
        if self.source_id == self.target_id:
            raise ContractError("connection.source_id and target_id must differ")
        if self.color.value not in CONNECTION_COLORS:
            raise ContractError(
                f"connection.color must be one of: {', '.join(CONNECTION_COLORS)}"
            )
        if self.style.value not in CONNECTION_STYLES:
            raise ContractError(
                f"connection.style must be one of: {', '.join(CONNECTION_STYLES)}"
            )

    @classmethod
    def from_dict(cls, value: Any, path: str = "connection") -> "Connection":
        item = _mapping(value, path)
        _check_keys(
            item,
            path,
            {"id", "source_id", "target_id", "color", "style"},
        )
        return cls(
            id=_text(item["id"], f"{path}.id"),
            source_id=_text(item["source_id"], f"{path}.source_id"),
            target_id=_text(item["target_id"], f"{path}.target_id"),
            color=_enum(Color, item["color"], f"{path}.color"),
            style=_enum(
                ConnectionStyle,
                item["style"],
                f"{path}.style",
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source_id": self.source_id,
            "target_id": self.target_id,
            "color": self.color.value,
            "style": self.style.value,
        }


@dataclass(frozen=True)
class Program:
    canvas: CanvasSpec
    objects: tuple[GameObject, ...]
    connections: tuple[Connection, ...] = ()
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ContractError(f"program.schema_version must be {SCHEMA_VERSION!r}")
        if not 1 <= len(self.objects) <= MAX_OBJECTS:
            raise ContractError(f"program must have 1..{MAX_OBJECTS} objects")
        if len(self.connections) > MAX_CONNECTIONS:
            raise ContractError(
                f"program may have at most {MAX_CONNECTIONS} connections"
            )

        expected_object_ids = tuple(f"obj_{i}" for i in range(len(self.objects)))
        actual_object_ids = tuple(obj.id for obj in self.objects)
        if actual_object_ids != expected_object_ids:
            raise ContractError(
                "objects must be ordered and use contiguous ids "
                f"{expected_object_ids}, got {actual_object_ids}"
            )

        object_ids = set(actual_object_ids)
        expected_connection_ids = tuple(
            f"rel_{i}" for i in range(len(self.connections))
        )
        actual_connection_ids = tuple(conn.id for conn in self.connections)
        if actual_connection_ids != expected_connection_ids:
            raise ContractError(
                "connections must be ordered and use contiguous ids "
                f"{expected_connection_ids}, got {actual_connection_ids}"
            )

        seen_pairs: set[tuple[str, str]] = set()
        for conn in self.connections:
            if conn.source_id not in object_ids:
                raise ContractError(
                    f"connection {conn.id} references missing source {conn.source_id}"
                )
            if conn.target_id not in object_ids:
                raise ContractError(
                    f"connection {conn.id} references missing target {conn.target_id}"
                )
            pair = (
                (conn.source_id, conn.target_id)
                if conn.source_id < conn.target_id
                else (conn.target_id, conn.source_id)
            )
            if pair in seen_pairs:
                raise ContractError(
                    f"duplicate connection between {pair[0]} and {pair[1]}"
                )
            seen_pairs.add(pair)

    @classmethod
    def from_dict(cls, value: Any, path: str = "program") -> "Program":
        item = _mapping(value, path)
        _check_keys(
            item,
            path,
            {"schema_version", "canvas", "objects", "connections"},
        )
        version = _schema_version(item, path)
        canvas = CanvasSpec.from_dict(item["canvas"], f"{path}.canvas")
        raw_objects = _sequence(item["objects"], f"{path}.objects")
        objects = tuple(
            GameObject.from_dict(raw, f"{path}.objects[{index}]")
            for index, raw in enumerate(raw_objects)
        )
        raw_connections = _sequence(item["connections"], f"{path}.connections")
        connections = tuple(
            Connection.from_dict(raw, f"{path}.connections[{index}]")
            for index, raw in enumerate(raw_connections)
        )
        return cls(
            schema_version=version,
            canvas=canvas,
            objects=objects,
            connections=connections,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "canvas": self.canvas.to_dict(),
            "objects": [obj.to_dict() for obj in self.objects],
            "connections": [conn.to_dict() for conn in self.connections],
        }


@dataclass(frozen=True)
class ConstraintCheck:
    constraint_id: str
    kind: ConstraintKind
    satisfied: bool
    confidence: float
    object_ids: tuple[str, ...] = ()
    relation_ids: tuple[str, ...] = ()
    evidence: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        _text(self.constraint_id, "constraint.constraint_id")
        if not 0.0 <= self.confidence <= 1.0:
            raise ContractError("constraint.confidence must be in [0, 1]")
        for object_id in self.object_ids:
            _text(object_id, "constraint.object_ids[]")
        for relation_id in self.relation_ids:
            _text(relation_id, "constraint.relation_ids[]")

    @classmethod
    def from_dict(
        cls,
        value: Any,
        path: str = "constraint",
    ) -> "ConstraintCheck":
        item = _mapping(value, path)
        _check_keys(
            item,
            path,
            {"constraint_id", "kind", "satisfied", "confidence", "evidence"},
            {"object_ids", "relation_ids"},
        )
        object_ids = tuple(
            _text(raw, f"{path}.object_ids[{index}]")
            for index, raw in enumerate(
                _sequence(item.get("object_ids", []), f"{path}.object_ids")
            )
        )
        relation_ids = tuple(
            _text(raw, f"{path}.relation_ids[{index}]")
            for index, raw in enumerate(
                _sequence(item.get("relation_ids", []), f"{path}.relation_ids")
            )
        )
        evidence = item["evidence"]
        if evidence is not None:
            evidence = _mapping(evidence, f"{path}.evidence")
        return cls(
            constraint_id=_text(item["constraint_id"], f"{path}.constraint_id"),
            kind=_enum(ConstraintKind, item["kind"], f"{path}.kind"),
            satisfied=_boolean(item["satisfied"], f"{path}.satisfied"),
            confidence=_number(item["confidence"], f"{path}.confidence"),
            object_ids=object_ids,
            relation_ids=relation_ids,
            evidence=evidence,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "constraint_id": self.constraint_id,
            "kind": self.kind.value,
            "satisfied": self.satisfied,
            "confidence": self.confidence,
            "object_ids": list(self.object_ids),
            "relation_ids": list(self.relation_ids),
            "evidence": dict(self.evidence) if self.evidence is not None else None,
        }


@dataclass(frozen=True)
class GeneratorOutput:
    request_id: str
    tokens: tuple[str, ...]
    ast: Program | None
    valid: bool
    errors: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ContractError(f"generator.schema_version must be {SCHEMA_VERSION!r}")
        _text(self.request_id, "generator.request_id")
        if self.valid and self.ast is None:
            raise ContractError("valid generator output must include an ast")
        if not self.valid and self.ast is not None:
            raise ContractError("invalid generator output must set ast to null")
        if self.valid and self.errors:
            raise ContractError("valid generator output must not include errors")
        if not self.valid and not self.errors:
            raise ContractError("invalid generator output must explain errors")
        if not self.tokens:
            raise ContractError("generator.tokens must not be empty")

    @classmethod
    def from_dict(
        cls,
        value: Any,
        path: str = "generator",
    ) -> "GeneratorOutput":
        item = _mapping(value, path)
        _check_keys(
            item,
            path,
            {
                "schema_version",
                "request_id",
                "tokens",
                "ast",
                "valid",
                "errors",
                "metadata",
            },
        )
        version = _schema_version(item, path)
        tokens = tuple(
            _text(raw, f"{path}.tokens[{index}]", allow_empty=False)
            for index, raw in enumerate(_sequence(item["tokens"], f"{path}.tokens"))
        )
        ast_raw = item["ast"]
        ast = None if ast_raw is None else Program.from_dict(ast_raw, f"{path}.ast")
        errors = tuple(
            _text(raw, f"{path}.errors[{index}]", allow_empty=False)
            for index, raw in enumerate(_sequence(item["errors"], f"{path}.errors"))
        )
        metadata = _mapping(item["metadata"], f"{path}.metadata")
        return cls(
            schema_version=version,
            request_id=_text(item["request_id"], f"{path}.request_id"),
            tokens=tokens,
            ast=ast,
            valid=_boolean(item["valid"], f"{path}.valid"),
            errors=errors,
            metadata=metadata,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "request_id": self.request_id,
            "tokens": list(self.tokens),
            "ast": self.ast.to_dict() if self.ast is not None else None,
            "valid": self.valid,
            "errors": list(self.errors),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class VerifierOutput:
    case_id: str
    global_score: float
    constraints: tuple[ConstraintCheck, ...]
    heatmap_ref: str | None = None
    calibrated: bool = False
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ContractError(f"verifier.schema_version must be {SCHEMA_VERSION!r}")
        _text(self.case_id, "verifier.case_id")
        if not 0.0 <= self.global_score <= 1.0:
            raise ContractError("verifier.global_score must be in [0, 1]")
        if not self.constraints:
            raise ContractError("verifier.constraints must not be empty")
        constraint_ids = [item.constraint_id for item in self.constraints]
        if len(constraint_ids) != len(set(constraint_ids)):
            raise ContractError("verifier constraint ids must be unique")

    @classmethod
    def from_dict(
        cls,
        value: Any,
        path: str = "verifier",
    ) -> "VerifierOutput":
        item = _mapping(value, path)
        _check_keys(
            item,
            path,
            {
                "schema_version",
                "case_id",
                "global_score",
                "constraints",
                "heatmap_ref",
                "calibrated",
            },
        )
        version = _schema_version(item, path)
        constraints = tuple(
            ConstraintCheck.from_dict(raw, f"{path}.constraints[{index}]")
            for index, raw in enumerate(
                _sequence(item["constraints"], f"{path}.constraints")
            )
        )
        heatmap_ref = item["heatmap_ref"]
        if heatmap_ref is not None:
            heatmap_ref = _text(heatmap_ref, f"{path}.heatmap_ref")
        return cls(
            schema_version=version,
            case_id=_text(item["case_id"], f"{path}.case_id"),
            global_score=_number(item["global_score"], f"{path}.global_score"),
            constraints=constraints,
            heatmap_ref=heatmap_ref,
            calibrated=_boolean(item["calibrated"], f"{path}.calibrated"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "case_id": self.case_id,
            "global_score": self.global_score,
            "constraints": [item.to_dict() for item in self.constraints],
            "heatmap_ref": self.heatmap_ref,
            "calibrated": self.calibrated,
        }


_EDIT_PAYLOAD_KEYS: dict[EditOp, set[str]] = {
    EditOp.MOVE: {"object_id", "x", "y"},
    EditOp.RECOLOR: {"object_id", "color"},
    EditOp.SET_SHAPE: {"object_id", "shape"},
    EditOp.RESIZE: {"object_id", "size"},
    EditOp.ADD_OBJECT: {"shape", "color", "x", "y", "size"},
    EditOp.REMOVE_OBJECT: {"object_id"},
    EditOp.ADD_CONNECTION: {
        "source_id",
        "target_id",
        "color",
        "style",
    },
    EditOp.SET_CONNECTION: {"relation_id", "color", "style"},
    EditOp.REMOVE_CONNECTION: {"relation_id"},
}


@dataclass(frozen=True)
class EditAction:
    action_id: str
    op: EditOp
    payload: Mapping[str, Any]
    reason_constraint_ids: tuple[str, ...] = ()
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ContractError(f"edit.schema_version must be {SCHEMA_VERSION!r}")
        _text(self.action_id, "edit.action_id")
        expected = _EDIT_PAYLOAD_KEYS[self.op]
        if set(self.payload) != expected:
            missing = sorted(expected - set(self.payload))
            unknown = sorted(set(self.payload) - expected)
            detail = []
            if missing:
                detail.append(f"missing {', '.join(missing)}")
            if unknown:
                detail.append(f"unknown {', '.join(unknown)}")
            raise ContractError(
                f"edit.payload for {self.op.value} has " + "; ".join(detail)
            )
        for constraint_id in self.reason_constraint_ids:
            _text(constraint_id, "edit.reason_constraint_ids[]")

        if self.op in {
            EditOp.MOVE,
            EditOp.RECOLOR,
            EditOp.SET_SHAPE,
            EditOp.RESIZE,
            EditOp.REMOVE_OBJECT,
        }:
            _text(self.payload["object_id"], "edit.payload.object_id")
        if self.op is EditOp.MOVE:
            x = _integer(self.payload["x"], "edit.payload.x")
            y = _integer(self.payload["y"], "edit.payload.y")
            if not 0 <= x < CANVAS_WIDTH or not 0 <= y < CANVAS_HEIGHT:
                raise ContractError("MOVE coordinates are outside the canvas")
        elif self.op is EditOp.RECOLOR:
            if self.payload["color"] not in OBJECT_COLORS:
                raise ContractError(
                    f"RECOLOR color must be one of: {', '.join(OBJECT_COLORS)}"
                )
        elif self.op is EditOp.SET_SHAPE:
            if self.payload["shape"] not in SHAPES:
                raise ContractError(
                    f"SET_SHAPE shape must be one of: {', '.join(SHAPES)}"
                )
        elif self.op is EditOp.RESIZE:
            size = _integer(self.payload["size"], "edit.payload.size")
            if not MIN_OBJECT_SIZE <= size <= MAX_OBJECT_SIZE:
                raise ContractError("RESIZE size is outside the allowed range")
        elif self.op is EditOp.ADD_OBJECT:
            if self.payload["shape"] not in SHAPES:
                raise ContractError(
                    f"ADD_OBJECT shape must be one of: {', '.join(SHAPES)}"
                )
            if self.payload["color"] not in OBJECT_COLORS:
                raise ContractError(
                    f"ADD_OBJECT color must be one of: {', '.join(OBJECT_COLORS)}"
                )
            x = _integer(self.payload["x"], "edit.payload.x")
            y = _integer(self.payload["y"], "edit.payload.y")
            size = _integer(self.payload["size"], "edit.payload.size")
            if not 0 <= x < CANVAS_WIDTH or not 0 <= y < CANVAS_HEIGHT:
                raise ContractError("ADD_OBJECT coordinates are outside the canvas")
            if not MIN_OBJECT_SIZE <= size <= MAX_OBJECT_SIZE:
                raise ContractError("ADD_OBJECT size is outside the allowed range")
        elif self.op is EditOp.ADD_CONNECTION:
            source_id = _text(
                self.payload["source_id"],
                "edit.payload.source_id",
            )
            target_id = _text(
                self.payload["target_id"],
                "edit.payload.target_id",
            )
            if source_id == target_id:
                raise ContractError("ADD_CONNECTION endpoints must differ")
            if self.payload["color"] not in CONNECTION_COLORS:
                raise ContractError(
                    "ADD_CONNECTION color must be one of: "
                    + ", ".join(CONNECTION_COLORS)
                )
            if self.payload["style"] not in CONNECTION_STYLES:
                raise ContractError(
                    "ADD_CONNECTION style must be one of: "
                    + ", ".join(CONNECTION_STYLES)
                )
        elif self.op is EditOp.SET_CONNECTION:
            _text(
                self.payload["relation_id"],
                "edit.payload.relation_id",
            )
            if self.payload["color"] not in CONNECTION_COLORS:
                raise ContractError(
                    "SET_CONNECTION color must be one of: "
                    + ", ".join(CONNECTION_COLORS)
                )
            if self.payload["style"] not in CONNECTION_STYLES:
                raise ContractError(
                    "SET_CONNECTION style must be one of: "
                    + ", ".join(CONNECTION_STYLES)
                )
        elif self.op is EditOp.REMOVE_CONNECTION:
            _text(
                self.payload["relation_id"],
                "edit.payload.relation_id",
            )

    @classmethod
    def from_dict(cls, value: Any, path: str = "edit") -> "EditAction":
        item = _mapping(value, path)
        _check_keys(
            item,
            path,
            {
                "schema_version",
                "action_id",
                "op",
                "payload",
                "reason_constraint_ids",
            },
        )
        version = _schema_version(item, path)
        payload = _mapping(item["payload"], f"{path}.payload")
        reason_ids = tuple(
            _text(raw, f"{path}.reason_constraint_ids[{index}]")
            for index, raw in enumerate(
                _sequence(
                    item["reason_constraint_ids"],
                    f"{path}.reason_constraint_ids",
                )
            )
        )
        return cls(
            schema_version=version,
            action_id=_text(item["action_id"], f"{path}.action_id"),
            op=_enum(EditOp, item["op"], f"{path}.op"),
            payload=payload,
            reason_constraint_ids=reason_ids,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "action_id": self.action_id,
            "op": self.op.value,
            "payload": dict(self.payload),
            "reason_constraint_ids": list(self.reason_constraint_ids),
        }


@dataclass(frozen=True)
class CandidateEdit:
    action: EditAction
    score: float

    def __post_init__(self) -> None:
        _number(self.score, "candidate.score")

    @classmethod
    def from_dict(
        cls,
        value: Any,
        path: str = "candidate",
    ) -> "CandidateEdit":
        item = _mapping(value, path)
        _check_keys(item, path, {"action", "score"})
        return cls(
            action=EditAction.from_dict(item["action"], f"{path}.action"),
            score=_number(item["score"], f"{path}.score"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"action": self.action.to_dict(), "score": self.score}


@dataclass(frozen=True)
class ReviserOutput:
    selected_action_id: str | None
    should_stop: bool
    candidates: tuple[CandidateEdit, ...] = ()
    stop_reason: str | None = None
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ContractError(f"reviser.schema_version must be {SCHEMA_VERSION!r}")
        ids = [item.action.action_id for item in self.candidates]
        if len(ids) != len(set(ids)):
            raise ContractError("reviser candidate action ids must be unique")
        if self.should_stop:
            if self.selected_action_id is not None:
                raise ContractError("a stopping decision must not select an action")
            if not self.stop_reason:
                raise ContractError("a stopping decision must provide stop_reason")
        else:
            if self.selected_action_id is None:
                raise ContractError("a non-stopping decision must select an action")
            if self.selected_action_id not in ids:
                raise ContractError(
                    "selected_action_id must reference a candidate action"
                )

    @classmethod
    def from_dict(
        cls,
        value: Any,
        path: str = "reviser",
    ) -> "ReviserOutput":
        item = _mapping(value, path)
        _check_keys(
            item,
            path,
            {
                "schema_version",
                "selected_action_id",
                "should_stop",
                "candidates",
                "stop_reason",
            },
        )
        version = _schema_version(item, path)
        selected = item["selected_action_id"]
        if selected is not None:
            selected = _text(selected, f"{path}.selected_action_id")
        stop_reason = item["stop_reason"]
        if stop_reason is not None:
            stop_reason = _text(stop_reason, f"{path}.stop_reason")
        candidates = tuple(
            CandidateEdit.from_dict(raw, f"{path}.candidates[{index}]")
            for index, raw in enumerate(
                _sequence(item["candidates"], f"{path}.candidates")
            )
        )
        return cls(
            schema_version=version,
            selected_action_id=selected,
            should_stop=_boolean(item["should_stop"], f"{path}.should_stop"),
            candidates=candidates,
            stop_reason=stop_reason,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "selected_action_id": self.selected_action_id,
            "should_stop": self.should_stop,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "stop_reason": self.stop_reason,
        }


@dataclass(frozen=True)
class AgentState:
    case_id: str
    instruction: str
    step: int
    budget: int
    program: Program
    verification: VerifierOutput | None
    history: tuple[Mapping[str, Any], ...]
    status: AgentStatus
    stop_reason: str | None = None
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ContractError(
                f"agent_state.schema_version must be {SCHEMA_VERSION!r}"
            )
        _text(self.case_id, "agent_state.case_id")
        _text(self.instruction, "agent_state.instruction")
        if not 1 <= self.budget <= MAX_EDIT_STEPS:
            raise ContractError(f"agent_state.budget must be in [1, {MAX_EDIT_STEPS}]")
        if not 0 <= self.step <= self.budget:
            raise ContractError("agent_state.step must be in [0, budget]")
        if self.verification is not None and self.verification.case_id != self.case_id:
            raise ContractError("verification.case_id must match agent state case_id")
        for index, event in enumerate(self.history):
            _mapping(event, f"agent_state.history[{index}]")
        if self.status is AgentStatus.RUNNING and self.stop_reason is not None:
            raise ContractError("running agent state must not include stop_reason")
        if self.status in {AgentStatus.STOPPED, AgentStatus.ERROR}:
            if not self.stop_reason:
                raise ContractError(
                    f"{self.status.value} agent state must include stop_reason"
                )

    @classmethod
    def from_dict(
        cls,
        value: Any,
        path: str = "agent_state",
    ) -> "AgentState":
        item = _mapping(value, path)
        _check_keys(
            item,
            path,
            {
                "schema_version",
                "case_id",
                "instruction",
                "step",
                "budget",
                "program",
                "verification",
                "history",
                "status",
                "stop_reason",
            },
        )
        version = _schema_version(item, path)
        verification_raw = item["verification"]
        verification = (
            None
            if verification_raw is None
            else VerifierOutput.from_dict(
                verification_raw,
                f"{path}.verification",
            )
        )
        history = tuple(
            _mapping(raw, f"{path}.history[{index}]")
            for index, raw in enumerate(_sequence(item["history"], f"{path}.history"))
        )
        stop_reason = item["stop_reason"]
        if stop_reason is not None:
            stop_reason = _text(stop_reason, f"{path}.stop_reason")
        return cls(
            schema_version=version,
            case_id=_text(item["case_id"], f"{path}.case_id"),
            instruction=_text(item["instruction"], f"{path}.instruction"),
            step=_integer(item["step"], f"{path}.step"),
            budget=_integer(item["budget"], f"{path}.budget"),
            program=Program.from_dict(item["program"], f"{path}.program"),
            verification=verification,
            history=history,
            status=_enum(AgentStatus, item["status"], f"{path}.status"),
            stop_reason=stop_reason,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "case_id": self.case_id,
            "instruction": self.instruction,
            "step": self.step,
            "budget": self.budget,
            "program": self.program.to_dict(),
            "verification": (
                self.verification.to_dict() if self.verification is not None else None
            ),
            "history": [dict(item) for item in self.history],
            "status": self.status.value,
            "stop_reason": self.stop_reason,
        }

"""Executable edit-action semantics shared by the reviser and controller."""

from __future__ import annotations

from canvasagent.schema import (
    Color,
    Connection,
    ConnectionStyle,
    ContractError,
    EditAction,
    EditOp,
    GameObject,
    Program,
    Shape,
)


def _object_index(program: Program, object_id: str) -> int:
    for index, obj in enumerate(program.objects):
        if obj.id == object_id:
            return index
    raise ContractError(f"unknown object id {object_id!r}")


def _relation_index(program: Program, relation_id: str) -> int:
    for index, connection in enumerate(program.connections):
        if connection.id == relation_id:
            return index
    raise ContractError(f"unknown relation id {relation_id!r}")


def _normalize_parts(
    canvas,
    raw_objects: list[GameObject],
    raw_connections: list[Connection],
) -> Program:
    objects = tuple(
        GameObject(
            id=f"obj_{index}",
            shape=obj.shape,
            color=obj.color,
            x=obj.x,
            y=obj.y,
            size=obj.size,
        )
        for index, obj in enumerate(raw_objects)
    )
    old_to_new = {old.id: new.id for old, new in zip(raw_objects, objects, strict=True)}
    connections = tuple(
        Connection(
            id=f"rel_{index}",
            source_id=old_to_new[connection.source_id],
            target_id=old_to_new[connection.target_id],
            color=connection.color,
            style=connection.style,
        )
        for index, connection in enumerate(raw_connections)
    )
    return Program(
        canvas=canvas,
        objects=objects,
        connections=connections,
    )


def apply_edit(program: Program, action: EditAction) -> Program:
    """Apply one valid edit and return a new canonical program.

    Removing an object also removes incident connections. All ids are then
    reindexed so the AST remains canonical for tokenization and rendering.
    """

    objects = list(program.objects)
    connections = list(program.connections)
    payload = action.payload

    if action.op is EditOp.MOVE:
        index = _object_index(program, str(payload["object_id"]))
        obj = objects[index]
        objects[index] = GameObject(
            id=obj.id,
            shape=obj.shape,
            color=obj.color,
            x=int(payload["x"]),
            y=int(payload["y"]),
            size=obj.size,
        )
    elif action.op is EditOp.RECOLOR:
        index = _object_index(program, str(payload["object_id"]))
        obj = objects[index]
        objects[index] = GameObject(
            id=obj.id,
            shape=obj.shape,
            color=Color(str(payload["color"])),
            x=obj.x,
            y=obj.y,
            size=obj.size,
        )
    elif action.op is EditOp.SET_SHAPE:
        index = _object_index(program, str(payload["object_id"]))
        obj = objects[index]
        objects[index] = GameObject(
            id=obj.id,
            shape=Shape(str(payload["shape"])),
            color=obj.color,
            x=obj.x,
            y=obj.y,
            size=obj.size,
        )
    elif action.op is EditOp.RESIZE:
        index = _object_index(program, str(payload["object_id"]))
        obj = objects[index]
        objects[index] = GameObject(
            id=obj.id,
            shape=obj.shape,
            color=obj.color,
            x=obj.x,
            y=obj.y,
            size=int(payload["size"]),
        )
    elif action.op is EditOp.ADD_OBJECT:
        if len(objects) >= 4:
            raise ContractError("ADD_OBJECT would exceed the four-object limit")
        objects.append(
            GameObject(
                id=f"obj_{len(objects)}",
                shape=Shape(str(payload["shape"])),
                color=Color(str(payload["color"])),
                x=int(payload["x"]),
                y=int(payload["y"]),
                size=int(payload["size"]),
            )
        )
    elif action.op is EditOp.REMOVE_OBJECT:
        index = _object_index(program, str(payload["object_id"]))
        if len(objects) == 1:
            raise ContractError("the final object cannot be removed")
        removed_id = objects[index].id
        objects.pop(index)
        connections = [
            connection
            for connection in connections
            if connection.source_id != removed_id and connection.target_id != removed_id
        ]
    elif action.op is EditOp.ADD_CONNECTION:
        source_id = str(payload["source_id"])
        target_id = str(payload["target_id"])
        _object_index(program, source_id)
        _object_index(program, target_id)
        if len(connections) >= 6:
            raise ContractError("ADD_CONNECTION would exceed the connection limit")
        connections.append(
            Connection(
                id=f"rel_{len(connections)}",
                source_id=source_id,
                target_id=target_id,
                color=Color(str(payload["color"])),
                style=ConnectionStyle(str(payload["style"])),
            )
        )
    elif action.op is EditOp.REMOVE_CONNECTION:
        index = _relation_index(program, str(payload["relation_id"]))
        connections.pop(index)
    elif action.op is EditOp.SET_CONNECTION:
        index = _relation_index(program, str(payload["relation_id"]))
        connection = connections[index]
        connections[index] = Connection(
            id=connection.id,
            source_id=connection.source_id,
            target_id=connection.target_id,
            color=Color(str(payload["color"])),
            style=ConnectionStyle(str(payload["style"])),
        )
    else:
        raise ContractError(f"unsupported edit operation {action.op!r}")

    return _normalize_parts(program.canvas, objects, connections)

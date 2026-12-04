from __future__ import annotations

import json
import unittest
from pathlib import Path

from canvasagent.edit import apply_edit
from canvasagent.schema import EditAction, EditOp, Program


ROOT = Path(__file__).resolve().parents[1]
PROGRAM = Program.from_dict(
    json.loads((ROOT / "fixtures" / "sample_program.json").read_text(encoding="utf-8"))
)


def edit(op: EditOp, payload: dict, action_id: str = "test_edit") -> EditAction:
    return EditAction(action_id=action_id, op=op, payload=payload)


class EditActionTests(unittest.TestCase):
    def test_move(self) -> None:
        revised = apply_edit(
            PROGRAM,
            edit(
                EditOp.MOVE,
                {"object_id": "obj_2", "x": 1, "y": 1},
            ),
        )
        self.assertEqual(revised.objects[2].x, 1)
        self.assertEqual(revised.objects[2].y, 1)

    def test_recolor(self) -> None:
        revised = apply_edit(
            PROGRAM,
            edit(
                EditOp.RECOLOR,
                {"object_id": "obj_1", "color": "green"},
            ),
        )
        self.assertEqual(revised.objects[1].color.value, "green")

    def test_resize(self) -> None:
        revised = apply_edit(
            PROGRAM,
            edit(
                EditOp.RESIZE,
                {"object_id": "obj_2", "size": 3},
            ),
        )
        self.assertEqual(revised.objects[2].size, 3)

    def test_set_shape(self) -> None:
        revised = apply_edit(
            PROGRAM,
            edit(
                EditOp.SET_SHAPE,
                {"object_id": "obj_2", "shape": "star"},
            ),
        )
        self.assertEqual(revised.objects[2].shape.value, "star")

    def test_remove_object_cascades_connection_and_reindexes(self) -> None:
        revised = apply_edit(
            PROGRAM,
            edit(
                EditOp.REMOVE_OBJECT,
                {"object_id": "obj_0"},
            ),
        )
        self.assertEqual(
            [obj.id for obj in revised.objects],
            [
                "obj_0",
                "obj_1",
                "obj_2",
            ],
        )
        self.assertEqual(revised.connections, ())
        self.assertEqual(revised.to_dict()["objects"][0]["shape"], "square")

    def test_add_object(self) -> None:
        three_object_program = Program(
            canvas=PROGRAM.canvas,
            objects=PROGRAM.objects[:3],
            connections=(),
        )
        revised = apply_edit(
            three_object_program,
            edit(
                EditOp.ADD_OBJECT,
                {
                    "shape": "star",
                    "color": "yellow",
                    "x": 8,
                    "y": 8,
                    "size": 1,
                },
            ),
        )
        self.assertEqual(len(revised.objects), 4)
        self.assertEqual(revised.objects[-1].id, "obj_3")

    def test_add_connection(self) -> None:
        base = Program(
            canvas=PROGRAM.canvas,
            objects=PROGRAM.objects,
            connections=(),
        )
        revised = apply_edit(
            base,
            edit(
                EditOp.ADD_CONNECTION,
                {
                    "source_id": "obj_2",
                    "target_id": "obj_3",
                    "color": "green",
                    "style": "line",
                },
            ),
        )
        self.assertEqual(len(revised.connections), 1)
        self.assertEqual(revised.connections[0].id, "rel_0")

    def test_remove_connection(self) -> None:
        revised = apply_edit(
            PROGRAM,
            edit(
                EditOp.REMOVE_CONNECTION,
                {"relation_id": "rel_0"},
            ),
        )
        self.assertEqual(revised.connections, ())

    def test_set_connection(self) -> None:
        revised = apply_edit(
            PROGRAM,
            edit(
                EditOp.SET_CONNECTION,
                {
                    "relation_id": "rel_0",
                    "color": "green",
                    "style": "line",
                },
            ),
        )
        self.assertEqual(revised.connections[0].color.value, "green")
        self.assertEqual(revised.connections[0].style.value, "line")

    def test_cannot_remove_final_object(self) -> None:
        one_object_program = Program(
            canvas=PROGRAM.canvas,
            objects=PROGRAM.objects[:1],
            connections=(),
        )
        with self.assertRaises(ValueError):
            apply_edit(
                one_object_program,
                edit(
                    EditOp.REMOVE_OBJECT,
                    {"object_id": "obj_0"},
                ),
            )


if __name__ == "__main__":
    unittest.main()

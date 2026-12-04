from __future__ import annotations

import unittest
from typing import Any

from canvasagent.language.instruction_parser import (
    InstructionParseError,
    parse_instruction,
)
from canvasagent.dsl.constants import MAX_CONNECTIONS
from canvasagent.training.dataset import read_jsonl

from tests.test_contracts import ROOT


class InstructionParserTests(unittest.TestCase):
    records: list[dict[str, Any]]

    @classmethod
    def setUpClass(cls) -> None:
        cls.records = read_jsonl(ROOT / "data" / "generated" / "train.jsonl")[:500]

    def test_all_controlled_templates_round_trip_to_constraints(self) -> None:
        for record in self.records:
            parsed = parse_instruction(record["instruction"])
            self.assertEqual(
                [dict(item) for item in parsed.constraints],
                record["constraints"],
                msg=record["case_id"],
            )

    def test_accepts_second_connection_template(self) -> None:
        parsed = parse_instruction(
            "Draw exactly 2 objects on a nine by nine grid. "
            "Object 1 is a red circle at x 1, y 2, size 1. "
            "Object 2 is a blue square at x 6, y 5, size 2. "
            "Object 2 is right of object 1. "
            "Draw a green line from object 1 to object 2."
        )
        self.assertIn(
            "connection_obj_0_obj_1_green_line",
            [item["constraint_id"] for item in parsed.constraints],
        )

    def test_rejects_missing_objects(self) -> None:
        with self.assertRaises(InstructionParseError):
            parse_instruction("Please draw a beautiful scene.")

    def test_single_object_canonical_instruction_is_singular(self) -> None:
        parsed = parse_instruction(
            "Draw exactly 1 object on a nine by nine grid. "
            "Object 1 is a red circle at x 4, y 4, size 3."
        )
        self.assertTrue(parsed.instruction.startswith("Draw exactly 1 object on "))

    def test_rejects_duplicate_relation(self) -> None:
        with self.assertRaisesRegex(
            InstructionParseError, "relation is described twice"
        ):
            parse_instruction(
                "Draw exactly 2 objects on a nine by nine grid. "
                "Object 1 is a red circle at x 1, y 2, size 1. "
                "Object 2 is a blue square at x 6, y 5, size 1. "
                "Object 1 is left of object 2. "
                "Object 1 is left of object 2."
            )

    def test_rejects_duplicate_connection(self) -> None:
        with self.assertRaisesRegex(
            InstructionParseError,
            "connection is described twice",
        ):
            parse_instruction(
                "Draw exactly 2 objects on a nine by nine grid. "
                "Object 1 is a red circle at x 1, y 2, size 1. "
                "Object 2 is a blue square at x 6, y 5, size 1. "
                "Connect object 1 to object 2 with a green line. "
                "Draw a green line from object 1 to object 2."
            )

    def test_rejects_too_many_connections(self) -> None:
        connections = [
            f"Connect object {source} to object {target} with a red line."
            for source, target in [
                (1, 2),
                (2, 1),
                (1, 3),
                (3, 1),
                (1, 4),
                (4, 1),
                (2, 3),
            ]
        ]
        with self.assertRaisesRegex(
            InstructionParseError,
            f"at most {MAX_CONNECTIONS} connections",
        ):
            parse_instruction(
                "Draw exactly 4 objects on a nine by nine grid. "
                "Object 1 is a red circle at x 1, y 2, size 1. "
                "Object 2 is a blue square at x 6, y 5, size 1. "
                "Object 3 is a green star at x 2, y 6, size 1. "
                "Object 4 is a yellow triangle at x 5, y 1, size 1. "
                + " ".join(connections)
            )

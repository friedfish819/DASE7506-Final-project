from __future__ import annotations

import copy
import json
import unittest
from xml.etree import ElementTree
from pathlib import Path

from canvasagent.dsl.parser import parse_tokens
from canvasagent.dsl.tokenizer import tokenize_program
from canvasagent.render.svg import CELL, render_svg
from canvasagent.schema import (
    AgentState,
    ContractError,
    EditAction,
    EditOp,
    GeneratorOutput,
    Program,
    ReviserOutput,
    VerifierOutput,
)
from canvasagent.validation import (
    validate_generator_consistency,
    validate_verifier_references,
)


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "fixtures"


def load_json(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def edit(
    action_id: str,
    op: EditOp,
    payload: dict,
    reasons: list[str] | None = None,
) -> EditAction:
    return EditAction(
        action_id=action_id,
        op=op,
        payload=payload,
        reason_constraint_ids=tuple(reasons or []),
    )


class FixtureContractTests(unittest.TestCase):
    def test_program_fixture_roundtrip(self) -> None:
        raw = load_json("sample_program.json")
        program = Program.from_dict(raw)
        self.assertEqual(program.to_dict(), raw)

    def test_generator_fixture_roundtrip(self) -> None:
        raw = load_json("sample_generator_output.json")
        output = GeneratorOutput.from_dict(raw)
        self.assertEqual(output.to_dict(), raw)
        validate_generator_consistency(output)

    def test_verifier_fixture_roundtrip(self) -> None:
        raw = load_json("sample_verifier_output.json")
        output = VerifierOutput.from_dict(raw)
        self.assertEqual(output.to_dict(), raw)
        program = Program.from_dict(load_json("sample_program.json"))
        validate_verifier_references(output, program)

    def test_edit_fixture_roundtrip(self) -> None:
        raw = load_json("sample_edit_action.json")
        output = EditAction.from_dict(raw)
        self.assertEqual(output.to_dict(), raw)

    def test_reviser_fixture_roundtrip(self) -> None:
        raw = load_json("sample_reviser_output.json")
        output = ReviserOutput.from_dict(raw)
        self.assertEqual(output.to_dict(), raw)

    def test_agent_state_fixture_roundtrip(self) -> None:
        raw = load_json("sample_agent_state.json")
        output = AgentState.from_dict(raw)
        self.assertEqual(output.to_dict(), raw)

    def test_invalid_generator_fixture_is_structurally_valid(self) -> None:
        raw = load_json("invalid_generator_output.json")
        output = GeneratorOutput.from_dict(raw)
        self.assertFalse(output.valid)
        self.assertIsNone(output.ast)
        self.assertTrue(output.errors)
        parsed = parse_tokens(output.tokens)
        self.assertFalse(parsed.valid)
        validate_generator_consistency(output)

    def test_generator_token_ast_mismatch_rejected(self) -> None:
        raw = load_json("sample_generator_output.json")
        raw["tokens"][4] = "3"
        output = GeneratorOutput.from_dict(raw)
        with self.assertRaises(ContractError):
            validate_generator_consistency(output)


class TokenRoundTripTests(unittest.TestCase):
    def test_sample_roundtrip(self) -> None:
        program = Program.from_dict(load_json("sample_program.json"))
        generator = GeneratorOutput.from_dict(load_json("sample_generator_output.json"))
        tokens = tokenize_program(program)
        self.assertEqual(tokens, generator.tokens)
        parsed = parse_tokens(tokens)
        self.assertTrue(parsed.valid, parsed.errors)
        self.assertEqual(parsed.program, program)

    def test_token_order_is_canonical(self) -> None:
        program = Program.from_dict(load_json("sample_program.json"))
        tokens = tokenize_program(program)
        first_add = tokens.index("ADD")
        first_connect = tokens.index("CONNECT") if "CONNECT" in tokens else len(tokens)
        self.assertLess(first_add, first_connect)
        self.assertEqual(tokens[-1], "<EOS>")
        self.assertNotIn("MOVE", tokens)
        self.assertNotIn("RECOLOR", tokens)

    def test_invalid_order_rejected(self) -> None:
        tokens = (
            "<BOS>",
            "CONNECT",
            "0",
            "1",
            "red",
            "arrow",
            "ADD",
            "circle",
            "red",
            "2",
            "4",
            "1",
            "<EOS>",
        )
        result = parse_tokens(tokens)
        self.assertFalse(result.valid)
        self.assertIn("CONNECT source index", result.errors[0])

    def test_non_canonical_numeric_token_rejected(self) -> None:
        tokens = (
            "<BOS>",
            "ADD",
            "circle",
            "red",
            "02",
            "4",
            "1",
            "<EOS>",
        )
        result = parse_tokens(tokens)
        self.assertFalse(result.valid)
        self.assertIn("canonical vocabulary", result.errors[0])


class RendererTests(unittest.TestCase):
    def test_svg_is_deterministic_and_complete(self) -> None:
        program = Program.from_dict(load_json("sample_program.json"))
        first = render_svg(program)
        second = render_svg(program)
        self.assertEqual(first, second)
        self.assertIn('width="360"', first)
        self.assertIn('id="obj_0"', first)
        self.assertIn('data-shape="star"', first)
        self.assertIn("<polygon", first)
        self.assertEqual(first.count("</svg>"), 1)
        root = ElementTree.fromstring(first)
        self.assertTrue(root.tag.endswith("svg"))

    def test_size_controls_visible_scale(self) -> None:
        raw = load_json("sample_program.json")
        raw["connections"] = []
        raw["objects"] = [raw["objects"][0]]
        radii = []
        for size in (1, 2, 3):
            raw["objects"][0]["size"] = size
            svg = render_svg(Program.from_dict(raw))
            root = ElementTree.fromstring(svg)
            circle = next(
                (element for element in root.iter() if element.tag.endswith("circle")),
                None,
            )
            self.assertIsNotNone(circle)
            assert circle is not None
            radii.append(float(circle.attrib["r"]))
        self.assertEqual(radii, [CELL / 6.0, CELL / 3.0, CELL / 2.0])


class NegativeContractTests(unittest.TestCase):
    def test_non_canonical_object_ids_rejected(self) -> None:
        raw = load_json("sample_program.json")
        raw["objects"][1]["id"] = "object_1"
        with self.assertRaises(ContractError):
            Program.from_dict(raw)

    def test_missing_connection_target_rejected(self) -> None:
        raw = load_json("sample_program.json")
        raw["connections"][0]["target_id"] = "obj_99"
        with self.assertRaises(ContractError):
            Program.from_dict(raw)

    def test_unknown_color_rejected(self) -> None:
        raw = load_json("sample_program.json")
        raw["objects"][0]["color"] = "purple"
        with self.assertRaises(ContractError):
            Program.from_dict(raw)

    def test_edit_payload_rejects_unknown_key(self) -> None:
        raw = load_json("sample_edit_action.json")
        raw["payload"]["angle"] = 45
        with self.assertRaises(ContractError):
            EditAction.from_dict(raw)

    def test_edit_rejects_boolean_coordinate(self) -> None:
        raw = load_json("sample_edit_action.json")
        raw["payload"]["x"] = True
        with self.assertRaises(ContractError):
            EditAction.from_dict(raw)

    def test_verifier_duplicate_constraint_ids_rejected(self) -> None:
        raw = load_json("sample_verifier_output.json")
        raw["constraints"][1]["constraint_id"] = raw["constraints"][0]["constraint_id"]
        with self.assertRaises(ContractError):
            VerifierOutput.from_dict(raw)

    def test_verifier_unknown_object_reference_rejected(self) -> None:
        raw = load_json("sample_verifier_output.json")
        raw["constraints"][1]["object_ids"] = ["obj_99"]
        output = VerifierOutput.from_dict(raw)
        program = Program.from_dict(load_json("sample_program.json"))
        with self.assertRaises(ContractError):
            validate_verifier_references(output, program)

    def test_reviser_stop_requires_reason(self) -> None:
        raw = load_json("sample_reviser_output.json")
        raw["selected_action_id"] = None
        raw["should_stop"] = True
        raw["stop_reason"] = None
        with self.assertRaises(ContractError):
            ReviserOutput.from_dict(raw)

    def test_invalid_json_contract_missing_field_rejected(self) -> None:
        raw = copy.deepcopy(load_json("sample_generator_output.json"))
        del raw["metadata"]
        with self.assertRaises(ContractError):
            GeneratorOutput.from_dict(raw)


if __name__ == "__main__":
    unittest.main()

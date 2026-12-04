from __future__ import annotations

from dataclasses import replace
import unittest

from canvasagent.data.constraints import evaluate_constraints
from canvasagent.data.scene_generator import (
    GenerationConfig,
    generate_split_records,
    load_generation_config,
)
from canvasagent.language.text_tokenizer import (
    Vocabulary,
    normalize_text,
    tokenize_text,
)
from canvasagent.schema import Program

from tests.test_contracts import ROOT


class LanguageTokenizerTests(unittest.TestCase):
    def test_normalization_and_tokenization(self) -> None:
        text = "  Draw a red circle at x 2, y 4. "
        self.assertEqual(normalize_text(text), "draw a red circle at x 2, y 4.")
        self.assertEqual(
            tokenize_text(text),
            (
                "draw",
                "a",
                "red",
                "circle",
                "at",
                "x",
                "2",
                ",",
                "y",
                "4",
                ".",
            ),
        )

    def test_vocabulary_roundtrip(self) -> None:
        vocabulary = Vocabulary.build(
            ["Draw a red circle.", "Connect object 1 to object 2."]
        )
        encoded = vocabulary.encode_text("Draw a red circle.")
        self.assertEqual(
            vocabulary.decode(encoded),
            ["draw", "a", "red", "circle", "."],
        )
        self.assertTrue(vocabulary.contains("ADD"))
        self.assertTrue(vocabulary.contains("<SEP>"))


class SceneGeneratorTests(unittest.TestCase):
    config: GenerationConfig
    small_config: GenerationConfig

    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_generation_config(ROOT / "configs" / "data_splits.json")
        cls.small_config = replace(
            cls.config,
            splits={
                "train": {"count": 30, "inputs": "", "targets": ""},
                "validation": {"count": 20, "inputs": "", "targets": ""},
                "id_test": {"count": 20, "inputs": "", "targets": ""},
                "compositional": {"count": 20, "inputs": "", "targets": ""},
            },
        )

    def test_deterministic_generation(self) -> None:
        first = generate_split_records(
            self.small_config,
            "train",
            seen_instructions=set(),
            seen_programs=set(),
        )
        second = generate_split_records(
            self.small_config,
            "train",
            seen_instructions=set(),
            seen_programs=set(),
        )
        self.assertEqual(first, second)

    def test_targets_satisfy_constraints(self) -> None:
        records = generate_split_records(
            self.small_config,
            "train",
            seen_instructions=set(),
            seen_programs=set(),
        )
        for record in records:
            program = Program.from_dict(record["program"])
            results = evaluate_constraints(program, record["constraints"])
            self.assertTrue(all(result.satisfied for result in results))

    def test_train_and_validation_exclude_heldout_pairs(self) -> None:
        heldout = {
            tuple(pair)
            for pair in self.config.compositional_holdout["unseen_shape_color_pairs"]
        }
        seen_instructions: set[str] = set()
        seen_programs: set[str] = set()
        for split_name in ("train", "validation", "id_test"):
            records = generate_split_records(
                self.small_config,
                split_name,
                seen_instructions=seen_instructions,
                seen_programs=seen_programs,
            )
            for record in records:
                pairs = {
                    (obj["shape"], obj["color"]) for obj in record["program"]["objects"]
                }
                self.assertFalse(pairs & heldout)

    def test_compositional_records_have_ood_tags(self) -> None:
        records = generate_split_records(
            self.small_config,
            "compositional",
            seen_instructions=set(),
            seen_programs=set(),
        )
        for record in records:
            self.assertGreaterEqual(len(record["program"]["objects"]), 3)
            self.assertTrue(record["ood_tags"])
            self.assertTrue(
                all(tag.startswith("unseen_shape_color:") for tag in record["ood_tags"])
            )

    def test_constraint_checker_detects_changed_program(self) -> None:
        record = generate_split_records(
            self.small_config,
            "train",
            seen_instructions=set(),
            seen_programs=set(),
        )[0]
        program = Program.from_dict(record["program"])
        changed = Program.from_dict(record["program"])
        changed_dict = changed.to_dict()
        changed_dict["objects"][0]["x"] = (changed_dict["objects"][0]["x"] + 1) % 9
        changed = Program.from_dict(changed_dict)
        results = evaluate_constraints(changed, record["constraints"])
        self.assertTrue(any(not result.satisfied for result in results))


if __name__ == "__main__":
    unittest.main()

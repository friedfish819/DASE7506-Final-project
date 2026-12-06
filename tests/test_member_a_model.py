from __future__ import annotations

import json
import unittest

import torch

from canvasagent.generation.constrained import (
    GrammarState,
    generate_program,
)
from canvasagent.language.text_tokenizer import Vocabulary
from canvasagent.models.decoder import DecoderTransformer, TransformerConfig
from canvasagent.training.dataset import GeneratorDataset

from tests.test_contracts import FIXTURES


INSTRUCTION = (
    "Draw exactly 1 object on a nine by nine grid. "
    "Object 1 is a red circle at x 2, y 4, size 1."
)


def sample_record() -> dict:
    generator = json.loads(
        (FIXTURES / "sample_generator_output.json").read_text(encoding="utf-8")
    )
    return {
        "case_id": "sample_case",
        "instruction": INSTRUCTION,
        "tokens": generator["tokens"],
    }


class GeneratorDatasetTests(unittest.TestCase):
    def test_prompt_labels_are_masked(self) -> None:
        vocabulary = Vocabulary.build([INSTRUCTION])
        dataset = GeneratorDataset(
            [sample_record()],
            vocabulary,
            max_seq_len=192,
            connection_loss_weight=4.0,
        )
        example = dataset[0]
        prompt_length = int(example["prompt_length"])
        labels = example["labels"]
        self.assertTrue(torch.all(labels[: prompt_length - 1] == -100))
        expected_first_program_token = vocabulary.token_to_id["ADD"]
        self.assertEqual(
            int(labels[prompt_length - 1]),
            expected_first_program_token,
        )
        weights = example["token_weights"]
        self.assertTrue(torch.all(weights[: prompt_length - 1] == 0))
        self.assertTrue(torch.any(weights > 1.0))


class DecoderModelTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.vocabulary = Vocabulary.build([INSTRUCTION])
        self.config = TransformerConfig(
            vocab_size=len(self.vocabulary),
            max_seq_len=160,
            d_model=32,
            n_heads=4,
            n_layers=1,
            d_ff=64,
            dropout=0.0,
        )
        self.model = DecoderTransformer(self.config)

    def test_forward_shape_and_parameter_count(self) -> None:
        input_ids = torch.tensor(
            [
                [self.vocabulary.bos_id, self.vocabulary.token_to_id["ADD"]],
                [self.vocabulary.bos_id, self.vocabulary.pad_id],
            ]
        )
        attention_mask = torch.tensor(
            [
                [True, True],
                [True, False],
            ]
        )
        logits = self.model(input_ids, attention_mask)
        self.assertEqual(logits.shape, (2, 2, len(self.vocabulary)))
        self.assertLess(self.model.parameter_count(), 1_000_000)

    def test_grammar_generation_returns_valid_program(self) -> None:
        result = generate_program(
            self.model,
            self.vocabulary,
            INSTRUCTION,
            max_new_tokens=80,
            temperature=0.0,
        )
        self.assertTrue(result.valid, result.errors)
        self.assertIsNotNone(result.program)


class GrammarStateTests(unittest.TestCase):
    def test_object_and_connection_order(self) -> None:
        state = GrammarState()
        self.assertEqual(state.valid_tokens(), {"ADD"})
        state.advance("ADD")
        self.assertEqual(
            state.valid_tokens(),
            {"circle", "square", "triangle", "star"},
        )
        for token in ("circle", "red", "2", "4", "1"):
            state.advance(token)
        self.assertEqual(state.object_count, 1)
        self.assertIn("<EOS>", state.valid_tokens())
        self.assertIn("ADD", state.valid_tokens())
        self.assertNotIn("CONNECT", state.valid_tokens())
        for token in ("ADD", "square", "blue", "7", "4", "1"):
            state.advance(token)
        self.assertIn("CONNECT", state.valid_tokens())

    def test_connect_disallows_later_add(self) -> None:
        tokens = (
            "ADD",
            "circle",
            "red",
            "2",
            "4",
            "1",
            "ADD",
            "square",
            "blue",
            "7",
            "4",
            "1",
            "CONNECT",
            "0",
            "1",
            "yellow",
            "arrow",
        )
        state = GrammarState.from_tokens(tokens)
        self.assertNotIn("ADD", state.valid_tokens())
        self.assertIn("<EOS>", state.valid_tokens())

    def test_connection_not_offered_after_all_pairs_used(self) -> None:
        state = GrammarState.from_tokens(
            (
                "ADD",
                "circle",
                "red",
                "2",
                "4",
                "1",
                "ADD",
                "square",
                "blue",
                "7",
                "4",
                "1",
                "CONNECT",
                "0",
                "1",
                "yellow",
                "arrow",
            )
        )
        self.assertNotIn("CONNECT", state.valid_tokens())
        self.assertEqual(state.valid_tokens(), {"<EOS>"})

    def test_connection_sources_require_available_targets(self) -> None:
        state = GrammarState.from_tokens(
            (
                "ADD",
                "circle",
                "red",
                "0",
                "0",
                "1",
                "ADD",
                "square",
                "blue",
                "1",
                "1",
                "1",
                "ADD",
                "triangle",
                "green",
                "2",
                "2",
                "1",
                "CONNECT",
                "0",
                "1",
                "red",
                "arrow",
                "CONNECT",
                "0",
                "2",
                "blue",
                "line",
            )
        )
        state.advance("CONNECT")
        self.assertEqual(state.valid_tokens(), {"1", "2"})

    def test_required_size_locks_decoder_field(self) -> None:
        state = GrammarState.from_tokens(("ADD", "circle", "red", "2", "4"))
        self.assertEqual(state.valid_tokens(), {"1", "2", "3"})
        self.assertEqual(state.valid_tokens(required_object_sizes=(3,)), {"3"})


if __name__ == "__main__":
    unittest.main()

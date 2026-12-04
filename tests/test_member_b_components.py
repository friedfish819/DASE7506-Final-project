from __future__ import annotations

import unittest

import numpy as np
import torch

from canvasagent.language.text_tokenizer import Vocabulary
from canvasagent.training.dataset import build_vocabulary, read_jsonl
from canvasagent.verifier.calibration import (
    binary_metrics,
    expected_calibration_error,
    fit_temperature,
)
from canvasagent.verifier.constraint_features import (
    CONSTRAINT_FEATURE_DIM,
    constraint_localization_mask,
    constraint_to_features,
)
from canvasagent.verifier.dataset import (
    VerifierDataset,
    collate_verifier_batch,
)
from canvasagent.verifier.model import VerifierConfig, VisualVerifier
from canvasagent.verifier.perturbations import perturb_program
from canvasagent.verifier.inference import verify_program
from canvasagent.schema import Program
from canvasagent.vision.raster import render_rgb

from tests.test_contracts import ROOT


class MemberBComponentTests(unittest.TestCase):
    records: list[dict]
    vocabulary: Vocabulary
    dataset: VerifierDataset

    @classmethod
    def setUpClass(cls) -> None:
        cls.records = read_jsonl(ROOT / "data" / "generated" / "train.jsonl")[:8]
        cls.vocabulary = build_vocabulary(cls.records)
        cls.dataset = VerifierDataset(
            cls.records,
            cls.vocabulary,
            split_seed=7506001,
            image_size=72,
            max_text_len=160,
            include_negative=True,
        )

    def test_raster_is_deterministic_and_negative_changes_pixels(self) -> None:
        positive = self.dataset[0]
        negative = self.dataset[1]
        first = render_rgb(positive["current_program"], size=72)
        second = render_rgb(positive["current_program"], size=72)
        changed = render_rgb(negative["current_program"], size=72)
        self.assertEqual(first.shape, (72, 72, 3))
        self.assertTrue(np.array_equal(first, second))
        self.assertFalse(np.array_equal(first, changed))

    def test_constraint_features_and_masks(self) -> None:
        record = self.records[0]
        from canvasagent.schema import Program

        program = Program.from_dict(record["program"])
        for constraint in record["constraints"]:
            features = constraint_to_features(constraint)
            mask = constraint_localization_mask(constraint, program)
            self.assertEqual(features.shape, (CONSTRAINT_FEATURE_DIM,))
            self.assertEqual(mask.shape, (9, 9))
            self.assertGreater(mask.sum(), 0)

    def test_perturbation_has_at_least_one_false_constraint(self) -> None:
        record = self.records[0]
        from canvasagent.schema import Program

        program = Program.from_dict(record["program"])
        result = perturb_program(
            program,
            record["constraints"],
            seed=123,
        )
        self.assertTrue(any(not label for label in result.labels))
        self.assertTrue(result.false_constraint_ids)

    def test_dataset_positive_negative_and_collate(self) -> None:
        positive = self.dataset[0]
        negative = self.dataset[1]
        self.assertFalse(positive["is_negative"])
        self.assertTrue(negative["is_negative"])
        self.assertTrue(all(bool(value) for value in positive["labels"]))
        self.assertTrue(any(not bool(value) for value in negative["labels"]))
        batch = collate_verifier_batch(
            [positive, negative],
            pad_id=self.vocabulary.pad_id,
        )
        self.assertEqual(batch["images"].shape, (2, 3, 72, 72))
        self.assertEqual(batch["text_mask"].shape[0], 2)
        self.assertEqual(
            batch["constraint_features"].shape[0],
            batch["labels"].numel(),
        )

    def test_model_forward_shapes(self) -> None:
        batch = collate_verifier_batch(
            [self.dataset[0], self.dataset[1]],
            pad_id=self.vocabulary.pad_id,
        )
        config = VerifierConfig(
            vocab_size=len(self.vocabulary),
            pad_token_id=self.vocabulary.pad_id,
            constraint_feature_dim=CONSTRAINT_FEATURE_DIM,
            d_model=32,
            n_heads=4,
            text_layers=1,
            d_ff=64,
            conv_channels=(16, 24, 32),
        )
        model = VisualVerifier(config)
        outputs = model(
            batch["images"],
            batch["text_ids"],
            batch["text_mask"],
            batch["constraint_features"],
            batch["constraint_owner"],
        )
        self.assertEqual(
            outputs["logits"].shape,
            batch["labels"].shape,
        )
        self.assertEqual(
            outputs["attention"].shape[0],
            batch["labels"].numel(),
        )
        self.assertEqual(outputs["attention"].shape[-2:], (9, 9))

    def test_calibration_metrics(self) -> None:
        labels = np.array([0, 0, 1, 1])
        probabilities = np.array([0.1, 0.4, 0.6, 0.9])
        metrics = binary_metrics(labels, probabilities)
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertGreater(metrics["auc"], 0.99)
        self.assertLess(
            expected_calibration_error(labels, probabilities),
            0.5,
        )
        temperature, loss = fit_temperature(
            np.array([-2.0, -0.5, 0.5, 2.0]),
            labels,
        )
        self.assertGreater(temperature, 0)
        self.assertGreater(loss, 0)

    def test_contract_inference(self) -> None:
        record = self.records[0]
        program = Program.from_dict(record["program"])
        config = VerifierConfig(
            vocab_size=len(self.vocabulary),
            pad_token_id=self.vocabulary.pad_id,
            constraint_feature_dim=CONSTRAINT_FEATURE_DIM,
            d_model=32,
            n_heads=4,
            text_layers=1,
            d_ff=64,
            conv_channels=(16, 24, 32),
        )
        model = VisualVerifier(config)
        prediction = verify_program(
            model,
            self.vocabulary,
            program,
            record["instruction"],
            record["constraints"],
            case_id=record["case_id"],
            temperature=1.0,
        )
        self.assertEqual(
            len(prediction.output.constraints),
            len(record["constraints"]),
        )
        self.assertTrue(0.0 <= prediction.output.global_score <= 1.0)


if __name__ == "__main__":
    unittest.main()

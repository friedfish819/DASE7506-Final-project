from __future__ import annotations

import unittest
from typing import Any

import torch

from canvasagent.reviser.candidates import enumerate_candidates
from canvasagent.reviser.features import (
    ACTION_FEATURE_DIM,
    CONTEXT_FEATURE_DIM,
    encode_candidate,
    encode_context,
)
from canvasagent.reviser.model import RevisionPolicy, RevisionPolicyConfig
from canvasagent.schema import (
    ConstraintCheck,
    ConstraintKind,
    Program,
    VerifierOutput,
)
from canvasagent.training.dataset import read_jsonl
from canvasagent.verifier.perturbations import perturb_program

from tests.test_contracts import ROOT


class MemberCComponentTests(unittest.TestCase):
    record: dict[str, Any]
    program: Program
    verifier: VerifierOutput

    @classmethod
    def setUpClass(cls) -> None:
        cls.record = read_jsonl(ROOT / "data" / "generated" / "train.jsonl")[0]
        target = Program.from_dict(cls.record["program"])
        cls.program = perturb_program(
            target,
            cls.record["constraints"],
            seed=42,
        ).program
        cls.verifier = VerifierOutput(
            case_id=cls.record["case_id"],
            global_score=0.5,
            constraints=tuple(
                ConstraintCheck(
                    constraint_id=constraint["constraint_id"],
                    kind=ConstraintKind(constraint["kind"]),
                    satisfied=True,
                    confidence=0.5,
                    evidence={"probability_satisfied": 0.5},
                )
                for constraint in cls.record["constraints"]
            ),
            calibrated=True,
        )

    def test_candidate_generation(self) -> None:
        candidates = enumerate_candidates(
            self.program,
            self.record["constraints"],
            self.verifier,
            threshold=0.9,
        )
        self.assertGreater(len(candidates), 0)
        self.assertTrue(all(candidate.program is not None for candidate in candidates))

    def test_feature_dimensions(self) -> None:
        context = encode_context(
            self.program,
            self.verifier,
            threshold=0.7,
        )
        self.assertEqual(context.shape, (CONTEXT_FEATURE_DIM,))
        candidates = enumerate_candidates(
            self.program,
            self.record["constraints"],
            self.verifier,
            threshold=0.9,
        )
        action = encode_candidate(self.program, candidates[0], self.verifier)
        self.assertEqual(action.shape, (ACTION_FEATURE_DIM,))

    def test_policy_forward(self) -> None:
        model = RevisionPolicy(RevisionPolicyConfig())
        features = torch.zeros(
            4,
            CONTEXT_FEATURE_DIM + ACTION_FEATURE_DIM,
        )
        logits = model(features)
        self.assertEqual(logits.shape, (4,))
        self.assertLess(model.parameter_count(), 100_000)


if __name__ == "__main__":
    unittest.main()

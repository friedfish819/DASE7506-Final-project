"""Closed-loop generator-verifier-reviser controller."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from canvasagent.generation.constrained import (
    GenerationResult,
    generate_program,
    load_generator_checkpoint,
)
from canvasagent.reviser.candidates import enumerate_candidates
from canvasagent.reviser.checkpoint import load_reviser_checkpoint
from canvasagent.reviser.features import encode_candidate, encode_context
from canvasagent.schema import EditAction, Program, VerifierOutput
from canvasagent.verifier.checkpoint import load_verifier_checkpoint
from canvasagent.verifier.inference import VerificationPrediction, verify_program


@dataclass(frozen=True)
class AgentConfig:
    max_edits: int = 3
    max_candidate_attempts: int = 2
    max_candidates: int = 24
    verifier_threshold: float = 0.745
    stop_confidence: float = 0.99
    context_threshold: float = 0.5
    min_predicted_gain: float = 0.3
    min_verifier_improvement: float = 1e-6
    require_verifier_improvement: bool = True


@dataclass(frozen=True)
class AgentStep:
    step: int
    program: Program
    verification: VerifierOutput
    selected_action: EditAction | None
    predicted_gain: float | None
    candidate_count: int
    accepted: bool
    stop_reason: str | None


@dataclass(frozen=True)
class AgentResult:
    case_id: str
    instruction: str
    constraints: tuple[Mapping[str, Any], ...]
    generation: GenerationResult
    steps: tuple[AgentStep, ...]
    final_program: Program
    final_verification: VerifierOutput
    verification_calls: int


class CanvasAgent:
    def __init__(
        self,
        *,
        generator_checkpoint: str | Path,
        verifier_checkpoint: str | Path,
        verifier_calibration: str | Path,
        reviser_checkpoint: str | Path,
        config: AgentConfig | None = None,
        device: torch.device | str = "cpu",
    ):
        self.device = torch.device(device)
        self.config = config or AgentConfig()
        self.generator, self.generator_vocabulary, _ = load_generator_checkpoint(
            generator_checkpoint,
            device=self.device,
        )
        self.verifier, self.verifier_vocabulary, _ = load_verifier_checkpoint(
            verifier_checkpoint,
            device=self.device,
        )
        self.reviser, _ = load_reviser_checkpoint(
            reviser_checkpoint,
            device=self.device,
        )
        import json

        calibration = json.loads(Path(verifier_calibration).read_text(encoding="utf-8"))
        self.verifier_temperature = float(calibration["temperature"])
        self.verifier_threshold = float(
            calibration.get("threshold", self.config.verifier_threshold)
        )

    def _verify(
        self,
        program: Program,
        instruction: str,
        constraints: list[Mapping[str, Any]],
        *,
        case_id: str,
    ) -> VerificationPrediction:
        return verify_program(
            self.verifier,
            self.verifier_vocabulary,
            program,
            instruction,
            constraints,
            case_id=case_id,
            temperature=self.verifier_temperature,
            threshold=self.verifier_threshold,
            device=self.device,
        )

    def _score_candidates(
        self,
        program: Program,
        verification: VerifierOutput,
        candidates,
    ) -> list[float]:
        context = encode_context(
            program,
            verification,
            threshold=self.config.context_threshold,
        )
        features = np.array(
            [
                np.concatenate(
                    [
                        context,
                        encode_candidate(program, candidate, verification),
                    ]
                )
                for candidate in candidates
            ],
            dtype=np.float32,
        )
        with torch.inference_mode():
            scores = (
                self.reviser(torch.from_numpy(features).to(self.device)).cpu().numpy()
            )
        return [float(score) for score in scores]

    def run(
        self,
        *,
        case_id: str,
        instruction: str,
        constraints: list[Mapping[str, Any]],
        required_object_sizes: tuple[int, ...] | None = None,
    ) -> AgentResult:
        generation = generate_program(
            self.generator,
            self.generator_vocabulary,
            instruction,
            device=self.device,
            required_object_sizes=required_object_sizes,
        )
        if generation.program is None:
            raise ValueError(
                "generator produced an invalid program: " + "; ".join(generation.errors)
            )
        program = generation.program
        verification = self._verify(
            program,
            instruction,
            constraints,
            case_id=case_id,
        ).output
        steps = [
            AgentStep(
                step=0,
                program=program,
                verification=verification,
                selected_action=None,
                predicted_gain=None,
                candidate_count=0,
                accepted=True,
                stop_reason=None,
            )
        ]
        verification_calls = 1

        for step in range(1, self.config.max_edits + 1):
            if self._confident(verification):
                steps[-1] = AgentStep(
                    **{
                        **steps[-1].__dict__,
                        "stop_reason": "high_confidence_satisfied",
                    }
                )
                break
            candidates = enumerate_candidates(
                program,
                constraints,
                verification,
                threshold=self.config.stop_confidence,
                max_candidates=self.config.max_candidates,
            )
            if not candidates:
                steps[-1] = AgentStep(
                    **{
                        **steps[-1].__dict__,
                        "stop_reason": "no_candidates",
                    }
                )
                break
            scores = self._score_candidates(
                program,
                verification,
                candidates,
            )
            ranked = sorted(
                zip(scores, candidates, strict=True),
                key=lambda item: item[0],
                reverse=True,
            )
            accepted = False
            selected = None
            predicted_gain = None
            for score, candidate in ranked[: self.config.max_candidate_attempts]:
                if score < self.config.min_predicted_gain:
                    break
                candidate_verification = self._verify(
                    candidate.program,
                    instruction,
                    constraints,
                    case_id=case_id,
                )
                verification_calls += 1
                if (
                    candidate_verification.output.global_score
                    > verification.global_score + self.config.min_verifier_improvement
                    or not self.config.require_verifier_improvement
                ):
                    selected = candidate.action
                    predicted_gain = score
                    program = candidate.program
                    verification = candidate_verification.output
                    accepted = True
                    break
            steps.append(
                AgentStep(
                    step=step,
                    program=program,
                    verification=verification,
                    selected_action=selected,
                    predicted_gain=predicted_gain,
                    candidate_count=len(candidates),
                    accepted=accepted,
                    stop_reason=None if accepted else "no_improving_candidate",
                )
            )
            if not accepted:
                break

        final_check = self._verify(
            program,
            instruction,
            constraints,
            case_id=case_id,
        )
        verification_calls += 1
        verification = final_check.output
        if self._confident(verification):
            final_reason = "high_confidence_satisfied"
        elif len(steps) - 1 >= self.config.max_edits:
            final_reason = "max_edits_reached"
        else:
            final_reason = steps[-1].stop_reason or "completed"
        if steps[-1].verification is not verification:
            steps[-1] = AgentStep(
                **{
                    **steps[-1].__dict__,
                    "verification": verification,
                    "stop_reason": final_reason,
                }
            )
        return AgentResult(
            case_id=case_id,
            instruction=instruction,
            constraints=tuple(constraints),
            generation=generation,
            steps=tuple(steps),
            final_program=program,
            final_verification=verification,
            verification_calls=verification_calls,
        )

    def _confident(self, verification: VerifierOutput) -> bool:
        return all(
            float(
                check.evidence.get(
                    "probability_satisfied",
                    check.confidence,
                )
                if check.evidence is not None
                else check.confidence
            )
            >= self.config.stop_confidence
            for check in verification.constraints
        )

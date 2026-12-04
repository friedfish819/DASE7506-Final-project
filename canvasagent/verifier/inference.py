"""Reusable verifier inference that emits the shared VerifierOutput contract."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from canvasagent.language.text_tokenizer import Vocabulary
from canvasagent.schema import (
    ConstraintCheck,
    ConstraintKind,
    Program,
    VerifierOutput,
)
from canvasagent.verifier.calibration import sigmoid
from canvasagent.verifier.constraint_features import (
    CONSTRAINT_KIND_ORDER,
    constraints_to_feature_matrix,
    referenced_object_ids,
)
from canvasagent.verifier.model import VisualVerifier
from canvasagent.vision.raster import overlay_heatmap, render_rgb


@dataclass(frozen=True)
class VerificationPrediction:
    output: VerifierOutput
    probabilities: tuple[float, ...]
    attention: tuple[np.ndarray, ...]


def _relation_ids(
    program: Program,
    constraint: Mapping[str, Any],
) -> tuple[str, ...]:
    if constraint["kind"] != "connection":
        return ()
    arguments = constraint["arguments"]
    return tuple(
        connection.id
        for connection in program.connections
        if connection.source_id == arguments.get("source")
        and connection.target_id == arguments.get("target")
    )


@torch.inference_mode()
def verify_program(
    model: VisualVerifier,
    vocabulary: Vocabulary,
    program: Program,
    instruction: str,
    constraints: list[Mapping[str, Any]],
    *,
    case_id: str,
    temperature: float,
    threshold: float = 0.5,
    device: torch.device | str = "cpu",
    heatmap_dir: str | Path | None = None,
) -> VerificationPrediction:
    if not constraints:
        raise ValueError("constraints must not be empty")
    image = render_rgb(program, size=model.config.image_size)
    text_ids = (
        [vocabulary.bos_id] + vocabulary.encode_text(instruction) + [vocabulary.eos_id]
    )
    feature_matrix = constraints_to_feature_matrix(constraints)
    owner = torch.zeros(feature_matrix.shape[0], dtype=torch.long)
    output = model(
        torch.from_numpy(image)
        .permute(2, 0, 1)
        .float()
        .unsqueeze(0)
        .div_(255.0)
        .to(device),
        torch.tensor([text_ids], dtype=torch.long, device=device),
        torch.ones((1, len(text_ids)), dtype=torch.bool, device=device),
        torch.from_numpy(feature_matrix).to(device),
        owner.to(device),
    )
    probabilities = sigmoid(output["logits"].cpu().numpy() / max(temperature, 1e-6))
    attention = output["attention"].cpu().numpy()[:, 0]
    checks = []
    output_dir = Path(heatmap_dir) if heatmap_dir is not None else None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    for index, constraint in enumerate(constraints):
        probability = float(probabilities[index])
        kind = ConstraintKind(str(constraint["kind"]))
        relation_ids = _relation_ids(program, constraint)
        evidence: dict[str, Any] = {
            "probability_satisfied": probability,
            "kind_index": CONSTRAINT_KIND_ORDER.index(kind.value),
        }
        if output_dir is not None:
            overlay = overlay_heatmap(image, attention[index])
            heatmap_path = output_dir / f"{case_id}_{index:02d}.png"
            overlay.save(heatmap_path)
            evidence["heatmap_ref"] = (
                heatmap_path.relative_to(output_dir.parent).as_posix()
                if heatmap_path.parent.parent == output_dir.parent
                else str(heatmap_path)
            )
        satisfied = probability >= threshold
        checks.append(
            ConstraintCheck(
                constraint_id=str(constraint["constraint_id"]),
                kind=kind,
                satisfied=satisfied,
                confidence=max(probability, 1.0 - probability),
                object_ids=referenced_object_ids(constraint),
                relation_ids=relation_ids,
                evidence=evidence,
            )
        )
    verifier_output = VerifierOutput(
        case_id=case_id,
        global_score=float(probabilities.mean()),
        constraints=tuple(checks),
        heatmap_ref=None,
        calibrated=True,
    )
    return VerificationPrediction(
        output=verifier_output,
        probabilities=tuple(float(value) for value in probabilities),
        attention=tuple(attention[index] for index in range(len(attention))),
    )

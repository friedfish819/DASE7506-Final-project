"""Evaluate the generator + verifier + reviser loop on a data split."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from canvasagent.agent.controller import AgentConfig, CanvasAgent  # noqa: E402
from canvasagent.data.constraints import evaluate_constraints  # noqa: E402
from canvasagent.training.dataset import read_jsonl  # noqa: E402


SPLIT_PATHS = {
    "validation": (
        "data/generated/validation.jsonl",
        "data/generated/validation.jsonl",
    ),
    "id_test": (
        "data/generated/id_test.inputs.jsonl",
        "data/generated/id_test.targets.jsonl",
    ),
    "compositional": (
        "data/generated/compositional.inputs.jsonl",
        "data/generated/compositional.targets.jsonl",
    ),
}


def load_split(
    split: str,
    limit: int | None,
) -> list[dict[str, Any]]:
    input_path, target_path = SPLIT_PATHS[split]
    inputs = read_jsonl(ROOT / input_path)
    if input_path != target_path:
        targets = read_jsonl(ROOT / target_path)
        targets_by_id = {record["case_id"]: record for record in targets}
        inputs = [
            {
                **record,
                "program": targets_by_id[record["case_id"]]["program"],
                "ood_tags": targets_by_id[record["case_id"]]["ood_tags"],
            }
            for record in inputs
        ]
    return inputs[:limit] if limit is not None else inputs


def constraint_accuracy(
    program,
    constraints: Sequence[Mapping[str, Any]],
) -> tuple[float, float]:
    checks = evaluate_constraints(program, list(constraints))
    return (
        float(np.mean([check.satisfied for check in checks])),
        float(all(check.satisfied for check in checks)),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split",
        choices=sorted(SPLIT_PATHS),
        default="validation",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--stop-confidence", type=float, default=0.99)
    parser.add_argument("--max-candidate-attempts", type=int, default=2)
    parser.add_argument("--min-predicted-gain", type=float, default=0.3)
    parser.add_argument("--min-verifier-improvement", type=float, default=1e-6)
    parser.add_argument(
        "--accept-without-verifier-improvement",
        action="store_true",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts" / "agent" / "validation.json",
    )
    args = parser.parse_args()

    agent = CanvasAgent(
        generator_checkpoint=ROOT / "checkpoints" / "generator" / "best.pt",
        verifier_checkpoint=ROOT / "checkpoints" / "verifier" / "best.pt",
        verifier_calibration=ROOT / "checkpoints" / "verifier" / "calibration.json",
        reviser_checkpoint=ROOT / "checkpoints" / "reviser" / "best.pt",
        config=AgentConfig(
            max_edits=3,
            max_candidate_attempts=args.max_candidate_attempts,
            max_candidates=24,
            stop_confidence=args.stop_confidence,
            min_predicted_gain=args.min_predicted_gain,
            min_verifier_improvement=args.min_verifier_improvement,
            require_verifier_improvement=not args.accept_without_verifier_improvement,
        ),
        device=args.device,
    )
    records = load_split(args.split, args.limit)
    started = time.perf_counter()
    initial_rates = []
    final_rates = []
    initial_all = []
    final_all = []
    edit_counts = []
    verification_calls = []
    predictions = []
    for index, record in enumerate(records, start=1):
        result = agent.run(
            case_id=record["case_id"],
            instruction=record["instruction"],
            constraints=record["constraints"],
        )
        initial_accuracy, initial_success = constraint_accuracy(
            result.generation.program,
            record["constraints"],
        )
        final_accuracy, final_success = constraint_accuracy(
            result.final_program,
            record["constraints"],
        )
        initial_rates.append(initial_accuracy)
        final_rates.append(final_accuracy)
        initial_all.append(initial_success)
        final_all.append(final_success)
        edit_counts.append(
            sum(
                step.accepted and step.selected_action is not None
                for step in result.steps
            )
        )
        verification_calls.append(result.verification_calls)
        predictions.append(
            {
                "case_id": record["case_id"],
                "instruction": record["instruction"],
                "constraints": record["constraints"],
                "initial_program": (
                    result.generation.program.to_dict()
                    if result.generation.program is not None
                    else None
                ),
                "final_program": result.final_program.to_dict(),
                "initial_accuracy": initial_accuracy,
                "initial_all_satisfied": initial_success,
                "final_accuracy": final_accuracy,
                "final_all_satisfied": final_success,
                "edits": [
                    {
                        "step": step.step,
                        "action": (
                            step.selected_action.to_dict()
                            if step.selected_action is not None
                            else None
                        ),
                        "predicted_gain": step.predicted_gain,
                        "candidate_count": step.candidate_count,
                        "accepted": step.accepted,
                        "stop_reason": step.stop_reason,
                        "verification_global_score": step.verification.global_score,
                        "minimum_verification_probability": min(
                            float(
                                check.evidence.get(
                                    "probability_satisfied",
                                    check.confidence,
                                )
                                if check.evidence is not None
                                else check.confidence
                            )
                            for check in step.verification.constraints
                        ),
                        "program": step.program.to_dict(),
                    }
                    for step in result.steps
                ],
                "verification_calls": result.verification_calls,
            }
        )
        if index % 25 == 0 or index == len(records):
            print(f"evaluated {index}/{len(records)}")

    summary = {
        "split": args.split,
        "records": len(records),
        "initial_constraint_accuracy": float(np.mean(initial_rates)),
        "final_constraint_accuracy": float(np.mean(final_rates)),
        "initial_all_satisfied_rate": float(np.mean(initial_all)),
        "final_all_satisfied_rate": float(np.mean(final_all)),
        "absolute_success_gain": float(np.mean(final_all) - np.mean(initial_all)),
        "average_edits": float(np.mean(edit_counts)),
        "average_verification_calls": float(np.mean(verification_calls)),
        "transitions": {
            "correct_to_correct": sum(
                initial and final
                for initial, final in zip(initial_all, final_all, strict=True)
            ),
            "incorrect_to_correct": sum(
                (not initial) and final
                for initial, final in zip(initial_all, final_all, strict=True)
            ),
            "incorrect_to_incorrect": sum(
                (not initial) and (not final)
                for initial, final in zip(initial_all, final_all, strict=True)
            ),
            "correct_to_incorrect": sum(
                initial and (not final)
                for initial, final in zip(initial_all, final_all, strict=True)
            ),
        },
        "accepted_action_histogram": dict(
            sorted(
                Counter(
                    step["action"]["op"]
                    for row in predictions
                    for step in row["edits"]
                    if step["action"] is not None
                ).items()
            )
        ),
        "stop_reason_histogram": dict(
            sorted(
                Counter(
                    step["stop_reason"]
                    for row in predictions
                    for step in row["edits"]
                    if step["stop_reason"] is not None
                ).items()
            )
        ),
        "elapsed_seconds": time.perf_counter() - started,
        "predictions": predictions,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {key: value for key, value in summary.items() if key != "predictions"},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

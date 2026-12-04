"""Evaluate the frozen program generator with semantic constraints."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from canvasagent.data.constraints import evaluate_constraints  # noqa: E402
from canvasagent.generation.constrained import (  # noqa: E402
    generate_program,
    load_generator_checkpoint,
)
from canvasagent.schema import Program  # noqa: E402
from canvasagent.training.dataset import read_jsonl  # noqa: E402


SPLIT_FILES = {
    "validation": {
        "inputs": "data/generated/validation.jsonl",
        "targets": "data/generated/validation.jsonl",
    },
    "id_test": {
        "inputs": "data/generated/id_test.inputs.jsonl",
        "targets": "data/generated/id_test.targets.jsonl",
    },
    "compositional": {
        "inputs": "data/generated/compositional.inputs.jsonl",
        "targets": "data/generated/compositional.targets.jsonl",
    },
}


def join_split(
    split_name: str,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    paths = SPLIT_FILES[split_name]
    inputs = read_jsonl(ROOT / paths["inputs"])
    targets = read_jsonl(ROOT / paths["targets"])
    targets_by_id = {record["case_id"]: record for record in targets}
    return [(record, targets_by_id[record["case_id"]]) for record in inputs]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "checkpoints" / "generator" / "best.pt",
    )
    parser.add_argument(
        "--split",
        choices=sorted(SPLIT_FILES),
        default="validation",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts" / "generator" / "evaluation.json",
    )
    args = parser.parse_args()

    model, vocabulary, checkpoint = load_generator_checkpoint(
        args.checkpoint,
        device=args.device,
    )
    examples = join_split(args.split)
    if args.limit is not None:
        examples = examples[: args.limit]
    if not examples:
        raise RuntimeError("evaluation split is empty")

    started = time.perf_counter()
    valid_count = 0
    exact_program_count = 0
    all_constraints_count = 0
    kind_total: Counter[str] = Counter()
    kind_correct: Counter[str] = Counter()
    predictions: list[dict[str, Any]] = []
    for index, (input_record, target_record) in enumerate(examples, start=1):
        result = generate_program(
            model,
            vocabulary,
            input_record["instruction"],
            device=args.device,
            temperature=args.temperature,
            top_p=args.top_p,
        )
        constraint_results: list[dict[str, Any]] = []
        all_satisfied = False
        exact_program = False
        if result.program is not None:
            valid_count += 1
            exact_program = result.program.to_dict() == target_record["program"]
            exact_program_count += int(exact_program)
            checked = evaluate_constraints(
                result.program,
                input_record["constraints"],
            )
            constraint_results = [item.to_dict() for item in checked]
            for item in checked:
                kind_total[item.kind] += 1
                kind_correct[item.kind] += int(item.satisfied)
            all_satisfied = all(item.satisfied for item in checked)
            all_constraints_count += int(all_satisfied)
        else:
            for constraint in input_record["constraints"]:
                kind_total[str(constraint["kind"])] += 1

        predictions.append(
            {
                "case_id": input_record["case_id"],
                "instruction": input_record["instruction"],
                "generated": result.to_dict(),
                "constraints": constraint_results,
                "valid": result.valid,
                "exact_program": exact_program,
                "all_constraints": all_satisfied,
            }
        )
        if index % 50 == 0 or index == len(examples):
            print(f"evaluated {index}/{len(examples)}")

    elapsed = time.perf_counter() - started
    kind_accuracy = {
        kind: kind_correct[kind] / kind_total[kind] for kind in sorted(kind_total)
    }
    summary = {
        "split": args.split,
        "examples": len(examples),
        "checkpoint": str(args.checkpoint.relative_to(ROOT)),
        "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_validation_loss": checkpoint["val_loss"],
        "device": args.device,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "valid_program_rate": valid_count / len(examples),
        "exact_program_rate": exact_program_count / len(examples),
        "all_constraints_rate": all_constraints_count / len(examples),
        "constraint_accuracy_by_kind": kind_accuracy,
        "elapsed_seconds": elapsed,
        "seconds_per_example": elapsed / len(examples),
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

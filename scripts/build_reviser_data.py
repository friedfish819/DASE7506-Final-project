"""Build candidate-ranking data from frozen generator and verifier outputs."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from canvasagent.data.constraints import evaluate_constraints  # noqa: E402
from canvasagent.generation.constrained import (  # noqa: E402
    generate_program,
    load_generator_checkpoint,
)
from canvasagent.reviser.candidates import enumerate_candidates  # noqa: E402
from canvasagent.reviser.features import (  # noqa: E402
    encode_candidate,
    encode_context,
)
from canvasagent.schema import (  # noqa: E402
    ConstraintCheck,
    ConstraintKind,
    Program,
    VerifierOutput,
)
from canvasagent.training.dataset import read_jsonl  # noqa: E402
from canvasagent.verifier.calibration import sigmoid  # noqa: E402
from canvasagent.verifier.checkpoint import (  # noqa: E402
    load_verifier_checkpoint,
)
from canvasagent.verifier.dataset import (  # noqa: E402
    VerifierDataset,
    collate_verifier_batch,
)
from canvasagent.verifier.perturbations import perturb_program  # noqa: E402


def state_records(
    source_records: list[dict[str, Any]],
    generator_checkpoint: Path,
    *,
    generator_records: int,
    perturbed_records: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    generator, vocabulary, _ = load_generator_checkpoint(
        generator_checkpoint,
        device=device,
    )
    states: list[dict[str, Any]] = []
    for index, record in enumerate(source_records[:generator_records]):
        result = generate_program(
            generator,
            vocabulary,
            record["instruction"],
            device=device,
        )
        if result.program is None:
            continue
        checks = evaluate_constraints(result.program, record["constraints"])
        if all(check.satisfied for check in checks):
            continue
        states.append(
            {
                "case_id": f"generator_{index:06d}",
                "instruction": record["instruction"],
                "constraints": record["constraints"],
                "program": result.program.to_dict(),
                "source": "generator",
            }
        )
        if (index + 1) % 50 == 0:
            print(
                f"generator states: {index + 1}/{generator_records}, "
                f"kept {len(states)}"
            )

    perturb_start = generator_records
    for offset in range(perturbed_records):
        if perturb_start + offset >= len(source_records):
            break
        record = source_records[perturb_start + offset]
        target = Program.from_dict(record["program"])
        perturbation = perturb_program(
            target,
            record["constraints"],
            seed=8800 + offset,
        )
        current = perturbation.program
        if offset % 2 == 1:
            second = perturb_program(
                current,
                record["constraints"],
                seed=9900 + offset,
            )
            current = second.program
        states.append(
            {
                "case_id": f"perturbed_{offset:06d}",
                "instruction": record["instruction"],
                "constraints": record["constraints"],
                "program": current.to_dict(),
                "source": "perturbed",
            }
        )
    random.Random(7506).shuffle(states)
    return states


@torch.inference_mode()
def verifier_probabilities(
    states: list[dict[str, Any]],
    verifier_checkpoint: Path,
    calibration_path: Path,
    *,
    image_size: int,
    max_text_len: int,
    device: torch.device,
) -> list[dict[str, float]]:
    model, vocabulary, _ = load_verifier_checkpoint(
        verifier_checkpoint,
        device=device,
    )
    temperature = float(
        json.loads(calibration_path.read_text(encoding="utf-8"))["temperature"]
    )
    dataset = VerifierDataset(
        states,
        vocabulary,
        split_seed=7506001,
        image_size=image_size,
        max_text_len=max_text_len,
        include_negative=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0,
        collate_fn=lambda examples: collate_verifier_batch(
            examples,
            pad_id=vocabulary.pad_id,
        ),
    )
    all_probabilities: list[dict[str, float]] = []
    for batch in loader:
        outputs = model(
            batch["images"].to(device),
            batch["text_ids"].to(device),
            batch["text_mask"].to(device),
            batch["constraint_features"].to(device),
            batch["constraint_owner"].to(device),
        )
        probabilities = sigmoid(outputs["logits"].cpu().numpy() / temperature)
        owner = [int(value) for value in batch["constraint_owner"].tolist()]
        for row in range(len(batch["sample_ids"])):
            indices = [index for index, value in enumerate(owner) if value == row]
            state = states[len(all_probabilities)]
            all_probabilities.append(
                {
                    str(state["constraints"][position]["constraint_id"]): float(
                        probabilities[flat_index]
                    )
                    for position, flat_index in enumerate(indices)
                }
            )
    return all_probabilities


def make_verifier_output(
    state: dict[str, Any],
    probabilities: Mapping[str, float],
) -> VerifierOutput:
    checks = []
    for constraint in state["constraints"]:
        probability = float(probabilities[constraint["constraint_id"]])
        checks.append(
            ConstraintCheck(
                constraint_id=constraint["constraint_id"],
                kind=ConstraintKind(constraint["kind"]),
                satisfied=probability >= 0.5,
                confidence=max(probability, 1.0 - probability),
                object_ids=(),
                relation_ids=(),
                evidence={"probability_satisfied": probability},
            )
        )
    return VerifierOutput(
        case_id=state["case_id"],
        global_score=float(np.mean(list(probabilities.values()))),
        constraints=tuple(checks),
        calibrated=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "reviser.json",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--generator-state-records", type=int)
    parser.add_argument("--perturbed-state-records", type=int)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    data_config = config["data"]
    if args.generator_state_records is not None:
        data_config["generator_state_records"] = args.generator_state_records
    if args.perturbed_state_records is not None:
        data_config["perturbed_state_records"] = args.perturbed_state_records
    device = torch.device(args.device)
    torch.set_num_threads(8)
    source_records = read_jsonl(ROOT / data_config["train_path"])

    started = time.perf_counter()
    states = state_records(
        source_records,
        ROOT / data_config["generator_checkpoint"],
        generator_records=int(data_config["generator_state_records"]),
        perturbed_records=int(data_config["perturbed_state_records"]),
        device=device,
    )
    print(f"revision states: {len(states)}")
    probabilities = verifier_probabilities(
        states,
        ROOT / data_config["verifier_checkpoint"],
        ROOT / data_config["verifier_calibration"],
        image_size=72,
        max_text_len=160,
        device=device,
    )

    features: list[np.ndarray] = []
    gains: list[float] = []
    best_flags: list[int] = []
    group_ids: list[int] = []
    group_metadata: list[dict[str, Any]] = []
    action_counts: Counter[str] = Counter()
    for group_id, (state, probability_map) in enumerate(
        zip(states, probabilities, strict=True)
    ):
        current = Program.from_dict(state["program"])
        current_checks = evaluate_constraints(current, state["constraints"])
        current_reward = float(np.mean([check.satisfied for check in current_checks]))
        verifier = make_verifier_output(state, probability_map)
        context = encode_context(current, verifier, threshold=0.5)
        candidates = enumerate_candidates(
            current,
            state["constraints"],
            verifier,
            threshold=0.5,
            max_candidates=int(data_config["max_candidates"]),
        )
        if not candidates:
            continue
        group_features = []
        group_gains = []
        for candidate in candidates:
            checked = evaluate_constraints(
                candidate.program,
                state["constraints"],
            )
            reward = float(np.mean([check.satisfied for check in checked]))
            gain = max(0.0, reward - current_reward)
            group_features.append(
                np.concatenate(
                    [
                        context,
                        encode_candidate(current, candidate, verifier),
                    ]
                )
            )
            group_gains.append(gain)
            action_counts[candidate.action.op.value] += 1
        best_gain = max(group_gains)
        best_index = group_gains.index(best_gain)
        for candidate_features, gain in zip(
            group_features,
            group_gains,
            strict=True,
        ):
            features.append(np.array(candidate_features, dtype=np.float32))
            gains.append(float(gain))
            best_flags.append(int(gain == best_gain and best_gain > 0))
            group_ids.append(group_id)
        group_metadata.append(
            {
                "group_id": group_id,
                "case_id": state["case_id"],
                "source": state["source"],
                "current_reward": current_reward,
                "candidate_count": len(candidates),
                "best_action": candidates[best_index].action.to_dict(),
                "best_gain": best_gain,
            }
        )

    feature_dim = len(features[0]) if features else 0
    feature_array = np.array(features, dtype=np.float32)
    gain_array = np.asarray(gains, dtype=np.float32)
    best_array = np.asarray(best_flags, dtype=np.uint8)
    group_array = np.asarray(group_ids, dtype=np.int32)
    example_path = ROOT / data_config["example_path"]
    example_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        example_path,
        features=feature_array,
        gains=gain_array,
        best=best_array,
        group_ids=group_array,
    )
    manifest = {
        "states": len(states),
        "groups": len(group_metadata),
        "candidate_rows": len(features),
        "source_counts": dict(Counter(state["source"] for state in states)),
        "action_counts": dict(sorted(action_counts.items())),
        "mean_candidates_per_group": len(features) / len(group_metadata),
        "groups_with_positive_gain": sum(
            row["best_gain"] > 0 for row in group_metadata
        ),
        "feature_dim": feature_dim,
        "elapsed_seconds": time.perf_counter() - started,
        "example_path": data_config["example_path"],
        "groups_detail": group_metadata,
    }
    manifest_path = ROOT / data_config["manifest_path"]
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {key: value for key, value in manifest.items() if key != "groups_detail"},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

"""Evaluate the visual verifier on positive and targeted-negative images."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time
from typing import Any, cast

import numpy as np
import torch
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from canvasagent.training.dataset import read_jsonl  # noqa: E402
from canvasagent.verifier.calibration import (  # noqa: E402
    binary_auc,
    binary_metrics,
    sigmoid,
)
from canvasagent.verifier.checkpoint import (  # noqa: E402
    load_verifier_checkpoint,
)
from canvasagent.verifier.dataset import (  # noqa: E402
    VerifierDataset,
    collate_verifier_batch,
)


SPLIT_PATHS = {
    "validation": (
        "data/generated/validation.jsonl",
        "data/generated/validation.jsonl",
        7506002,
    ),
    "id_test": (
        "data/generated/id_test.inputs.jsonl",
        "data/generated/id_test.targets.jsonl",
        7506003,
    ),
    "compositional": (
        "data/generated/compositional.inputs.jsonl",
        "data/generated/compositional.targets.jsonl",
        7506004,
    ),
}
KIND_NAMES = (
    "object_count",
    "shape",
    "color",
    "size",
    "position",
    "spatial_relation",
    "connection",
)


def load_split(
    name: str,
) -> list[dict[str, Any]]:
    input_path, target_path, _ = SPLIT_PATHS[name]
    inputs = read_jsonl(ROOT / input_path)
    if input_path == target_path:
        return inputs
    targets = read_jsonl(ROOT / target_path)
    targets_by_id = {record["case_id"]: record for record in targets}
    return [
        {
            **record,
            "program": targets_by_id[record["case_id"]]["program"],
            "ood_tags": targets_by_id[record["case_id"]]["ood_tags"],
        }
        for record in inputs
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "checkpoints" / "verifier" / "best.pt",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=ROOT / "checkpoints" / "verifier" / "calibration.json",
    )
    parser.add_argument(
        "--split",
        choices=sorted(SPLIT_PATHS),
        default="validation",
    )
    parser.add_argument("--limit-records", type=int)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threshold", type=float)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts" / "verifier" / "validation.json",
    )
    args = parser.parse_args()

    model, vocabulary, checkpoint = load_verifier_checkpoint(
        args.checkpoint,
        device=args.device,
    )
    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    temperature = float(calibration["temperature"])
    threshold = float(
        args.threshold
        if args.threshold is not None
        else calibration.get("threshold", 0.5)
    )
    records = load_split(args.split)
    if args.limit_records is not None:
        records = records[: args.limit_records]
    _, _, split_seed = SPLIT_PATHS[args.split]
    dataset = VerifierDataset(
        records,
        vocabulary,
        split_seed=split_seed,
        image_size=model.config.image_size,
        max_text_len=model.config.max_text_len,
        include_negative=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=lambda examples: collate_verifier_batch(
            examples,
            pad_id=vocabulary.pad_id,
        ),
    )

    all_labels: list[np.ndarray] = []
    all_probabilities: list[np.ndarray] = []
    all_kinds: list[np.ndarray] = []
    attn_mass_values: list[float] = []
    sample_predictions: list[dict[str, Any]] = []
    started = time.perf_counter()

    with torch.inference_mode():
        for batch in loader:
            outputs = model(
                batch["images"].to(args.device),
                batch["text_ids"].to(args.device),
                batch["text_mask"].to(args.device),
                batch["constraint_features"].to(args.device),
                batch["constraint_owner"].to(args.device),
            )
            logits = outputs["logits"].cpu().numpy()
            probabilities = sigmoid(logits / temperature)
            labels = batch["labels"].numpy()
            kinds = batch["kind_indices"].numpy()
            attention = outputs["attention"].cpu().numpy()[:, 0]
            masks = batch["masks"].numpy().reshape(-1, 9, 9)
            attention_mass = (attention * masks).sum(axis=(1, 2)) / np.maximum(
                masks.sum(axis=(1, 2)), 1.0
            )
            all_labels.append(labels)
            all_probabilities.append(probabilities)
            all_kinds.append(kinds)
            attn_mass_values.extend(float(value) for value in attention_mass.tolist())

            owner = [int(value) for value in batch["constraint_owner"].tolist()]
            for row, sample_id in enumerate(batch["sample_ids"]):
                indices = [index for index, value in enumerate(owner) if value == row]
                row_probs = probabilities[indices]
                row_labels = labels[indices]
                sample_predictions.append(
                    {
                        "sample_id": sample_id,
                        "case_id": batch["case_ids"][row],
                        "is_negative": bool(batch["is_negative"][row]),
                        "changed_kind": batch["changed_kinds"][row],
                        "predicted_all_satisfied": bool(np.all(row_probs >= threshold)),
                        "true_all_satisfied": bool(np.all(row_labels >= 0.5)),
                        "global_score": float(row_probs.mean()),
                        "constraints": [
                            {
                                "constraint_id": batch["constraint_ids"][index],
                                "kind": KIND_NAMES[int(kinds[index])],
                                "probability_satisfied": float(probabilities[index]),
                                "label_satisfied": bool(labels[index]),
                            }
                            for index in indices
                        ],
                    }
                )

    flat_labels = cast(np.ndarray, np.concatenate(all_labels))
    flat_probabilities = cast(np.ndarray, np.concatenate(all_probabilities))
    flat_kinds = cast(np.ndarray, np.concatenate(all_kinds))
    labels_array: list[float] = [
        float(value) for value in cast(list[Any], flat_labels.tolist())
    ]
    probabilities_array: list[float] = [
        float(value) for value in cast(list[Any], flat_probabilities.tolist())
    ]
    kinds_array: list[int] = [
        int(value) for value in cast(list[Any], flat_kinds.tolist())
    ]
    overall_metrics = binary_metrics(
        flat_labels,
        flat_probabilities,
        threshold=threshold,
    )
    kind_metrics: dict[str, dict[str, float]] = {}
    for kind_index, kind_name in enumerate(KIND_NAMES):
        selected = [
            index for index, value in enumerate(kinds_array) if value == kind_index
        ]
        if selected:
            kind_metrics[kind_name] = binary_metrics(
                np.asarray(
                    [labels_array[index] for index in selected],
                    dtype=np.float32,
                ),
                np.asarray(
                    [probabilities_array[index] for index in selected],
                    dtype=np.float32,
                ),
                threshold=threshold,
            )

    positives = [row for row in sample_predictions if not row["is_negative"]]
    negatives = [row for row in sample_predictions if row["is_negative"]]
    sample_auc = binary_auc(
        np.asarray(
            [1 if row["true_all_satisfied"] else 0 for row in sample_predictions],
            dtype=np.int64,
        ),
        np.asarray(
            [row["global_score"] for row in sample_predictions],
            dtype=np.float64,
        ),
    )
    summary = {
        "split": args.split,
        "checkpoint": str(args.checkpoint.relative_to(ROOT)),
        "checkpoint_epoch": checkpoint["epoch"],
        "temperature": temperature,
        "threshold": threshold,
        "records": len(records),
        "samples": len(sample_predictions),
        "constraints": len(labels_array),
        "elapsed_seconds": time.perf_counter() - started,
        "overall_metrics": overall_metrics,
        "metrics_by_kind": kind_metrics,
        "positive_satisfied_retention": float(
            sum(bool(row["predicted_all_satisfied"]) for row in positives)
            / max(1, len(positives))
        ),
        "negative_error_detection": float(
            sum(not row["predicted_all_satisfied"] for row in negatives)
            / max(1, len(negatives))
        ),
        "sample_all_satisfied_accuracy": float(
            sum(
                row["predicted_all_satisfied"] == row["true_all_satisfied"]
                for row in sample_predictions
            )
            / max(1, len(sample_predictions))
        ),
        "sample_global_score_auc": sample_auc,
        "mean_attention_mass_inside_reference_mask": float(
            sum(attn_mass_values) / max(1, len(attn_mass_values))
        ),
        "predictions": sample_predictions,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    printable = {key: value for key, value in summary.items() if key != "predictions"}
    print(json.dumps(printable, indent=2))


if __name__ == "__main__":
    main()

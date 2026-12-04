"""Calibrate temperature and the sample-level all-satisfied threshold."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from canvasagent.training.dataset import read_jsonl  # noqa: E402
from canvasagent.verifier.calibration import (  # noqa: E402
    bce,
    fit_group_threshold,
    fit_temperature,
)
from canvasagent.verifier.checkpoint import load_verifier_checkpoint  # noqa: E402
from canvasagent.verifier.dataset import (  # noqa: E402
    VerifierDataset,
    collate_verifier_batch,
)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "checkpoints" / "verifier" / "best.pt",
    )
    parser.add_argument(
        "--validation",
        type=Path,
        default=ROOT / "data" / "generated" / "validation.jsonl",
    )
    parser.add_argument("--max-records", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "checkpoints" / "verifier" / "calibration.json",
    )
    args = parser.parse_args()

    model, vocabulary, _ = load_verifier_checkpoint(
        args.checkpoint,
        device=args.device,
    )
    records = read_jsonl(args.validation)[: args.max_records]
    dataset = VerifierDataset(
        records,
        vocabulary,
        split_seed=7506002,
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

    all_logits = []
    all_labels = []
    sample_logits = []
    sample_labels = []
    for batch in loader:
        outputs = model(
            batch["images"].to(args.device),
            batch["text_ids"].to(args.device),
            batch["text_mask"].to(args.device),
            batch["constraint_features"].to(args.device),
            batch["constraint_owner"].to(args.device),
        )
        logits = outputs["logits"].cpu().numpy()
        labels = batch["labels"].numpy()
        all_logits.append(logits)
        all_labels.append(labels)
        owner = [int(value) for value in batch["constraint_owner"].tolist()]
        for row in range(len(batch["sample_ids"])):
            indices = [index for index, value in enumerate(owner) if value == row]
            sample_logits.append(logits[indices])
            sample_labels.append(labels[indices])

    flat_logits = np.concatenate(all_logits)
    flat_labels = np.concatenate(all_labels)
    temperature, calibrated_bce = fit_temperature(
        flat_logits,
        flat_labels,
    )
    threshold, balanced_accuracy = fit_group_threshold(
        sample_logits,
        sample_labels,
        temperature=temperature,
    )
    result = {
        "temperature": temperature,
        "threshold": threshold,
        "sample_balanced_accuracy": balanced_accuracy,
        "validation_bce_uncalibrated": bce(
            flat_logits,
            flat_labels,
        ),
        "validation_bce_calibrated": calibrated_bce,
        "validation_records": len(records),
        "validation_samples": len(dataset),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""Train the learned candidate scorer for Member C's revision policy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from canvasagent.reviser.model import (  # noqa: E402
    RevisionPolicy,
    RevisionPolicyConfig,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pairwise_rank_loss(
    scores: torch.Tensor,
    gains: torch.Tensor,
    groups: torch.Tensor,
    margin: float = 0.05,
) -> torch.Tensor:
    losses = []
    for group_id in torch.unique(groups):
        mask = groups == group_id
        group_scores = scores[mask]
        group_gains = gains[mask]
        best_gain = torch.max(group_gains)
        if float(best_gain) <= 0:
            continue
        best = group_gains == best_gain
        other = ~best
        if not bool(other.any()):
            continue
        losses.append(
            F.softplus(
                margin
                + group_scores[other].unsqueeze(0)
                - group_scores[best].max().reshape(1, 1)
            ).mean()
        )
    if not losses:
        return scores.sum() * 0.0
    return torch.stack(losses).mean()


def candidate_loss(
    scores: torch.Tensor,
    gains: torch.Tensor,
    best: torch.Tensor,
    groups: torch.Tensor,
    rank_loss_weight: float,
) -> torch.Tensor:
    weights = 1.0 + 4.0 * gains + 2.0 * best
    regression = ((scores - gains) ** 2 * weights).sum() / weights.sum()
    ranking = pairwise_rank_loss(scores, gains, groups)
    return regression + rank_loss_weight * ranking


@torch.inference_mode()
def evaluate(
    model: RevisionPolicy,
    loader: DataLoader,
    device: torch.device,
    rank_loss_weight: float,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    groups = 0
    top1_hits = 0
    zero_stop_correct = 0
    zero_groups = 0
    for features, gains, best, group_ids in loader:
        features = features.to(device)
        gains = gains.to(device)
        best = best.to(device)
        group_ids = group_ids.to(device)
        scores = model(features)
        total_loss += float(
            candidate_loss(
                scores,
                gains,
                best,
                group_ids,
                rank_loss_weight,
            )
        )
        for group_id in torch.unique(group_ids):
            mask = group_ids == group_id
            group_scores = scores[mask]
            group_gains = gains[mask]
            predicted = int(torch.argmax(group_scores))
            actual_best = float(torch.max(group_gains))
            top1_hits += int(float(group_gains[predicted]) == actual_best)
            if actual_best <= 0:
                zero_groups += 1
                zero_stop_correct += int(float(group_scores.max()) <= 0.01)
            groups += 1
    return {
        "loss": total_loss / max(1, len(loader)),
        "groups": float(groups),
        "top1_gain_accuracy": top1_hits / max(1, groups),
        "zero_gain_stop_accuracy": (
            zero_stop_correct / zero_groups if zero_groups else 1.0
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "reviser.json",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    data_config = config["data"]
    training = config["training"]
    if args.epochs is not None:
        training["epochs"] = args.epochs
    set_seed(int(training["seed"]))
    torch.set_num_threads(8)
    device = torch.device(args.device)

    archive = np.load(ROOT / data_config["example_path"])
    features = torch.from_numpy(archive["features"].astype(np.float32))
    gains = torch.from_numpy(archive["gains"].astype(np.float32))
    best = torch.from_numpy(archive["best"].astype(np.float32))
    group_ids = torch.from_numpy(archive["group_ids"].astype(np.int64))
    unique_groups = torch.unique(group_ids).numpy().tolist()
    rng = np.random.default_rng(int(training["seed"]))
    rng.shuffle(unique_groups)
    validation_count = max(
        1,
        int(len(unique_groups) * float(training["validation_fraction"])),
    )
    validation_groups = set(unique_groups[:validation_count])
    validation_mask = torch.tensor(
        [int(group) in validation_groups for group in group_ids.tolist()],
        dtype=torch.bool,
    )
    train_dataset = TensorDataset(
        features[~validation_mask],
        gains[~validation_mask],
        best[~validation_mask],
        group_ids[~validation_mask],
    )
    validation_dataset = TensorDataset(
        features[validation_mask],
        gains[validation_mask],
        best[validation_mask],
        group_ids[validation_mask],
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(training["batch_size"]),
        shuffle=True,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=int(training["batch_size"]),
        shuffle=False,
    )

    model_config = RevisionPolicyConfig(
        hidden_dim=int(training["hidden_dim"]),
        dropout=float(training["dropout"]),
    )
    model = RevisionPolicy(model_config).to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else ROOT / "checkpoints" / "reviser"
    )
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    history = []
    best_loss = float("inf")
    started = time.perf_counter()
    for epoch in range(1, int(training["epochs"]) + 1):
        model.train()
        total_loss = 0.0
        for feature_batch, gain_batch, best_batch, group_batch in train_loader:
            scores = model(feature_batch.to(device))
            loss = candidate_loss(
                scores,
                gain_batch.to(device),
                best_batch.to(device),
                group_batch.to(device),
                float(training["rank_loss_weight"]),
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
        validation = evaluate(
            model,
            validation_loader,
            device,
            float(training["rank_loss_weight"]),
        )
        row = {
            "epoch": epoch,
            "train_loss": total_loss / max(1, len(train_loader)),
            **validation,
            "elapsed_seconds": time.perf_counter() - started,
        }
        history.append(row)
        print(
            f"epoch={epoch} train_loss={row['train_loss']:.5f} "
            f"val_loss={row['loss']:.5f} "
            f"top1={row['top1_gain_accuracy']:.4f}"
        )
        if row["loss"] < best_loss:
            best_loss = row["loss"]
            torch.save(
                {
                    "format_version": "1",
                    "model_config": model_config.to_dict(),
                    "model_state": model.state_dict(),
                    "training_config": training,
                    "epoch": epoch,
                    "validation": validation,
                },
                output_dir / "best.pt",
            )
    summary = {
        "status": "complete",
        "parameter_count": model.parameter_count(),
        "candidate_rows": len(features),
        "train_candidate_rows": int((~validation_mask).sum()),
        "validation_candidate_rows": int(validation_mask.sum()),
        "train_groups": len(unique_groups) - validation_count,
        "validation_groups": validation_count,
        "best_validation_loss": best_loss,
        "history": history,
        "model_config": model_config.to_dict(),
        "training_config": training,
        "checkpoint": (output_dir / "best.pt").relative_to(ROOT).as_posix(),
    }
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"checkpoint: {output_dir / 'best.pt'}")


if __name__ == "__main__":
    main()

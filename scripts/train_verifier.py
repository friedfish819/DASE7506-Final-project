"""Train the text-conditioned visual verifier from scratch."""

from __future__ import annotations

import argparse
import json
import math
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
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from canvasagent.language.text_tokenizer import Vocabulary  # noqa: E402
from canvasagent.training.dataset import build_vocabulary, read_jsonl  # noqa: E402
from canvasagent.verifier.calibration import (  # noqa: E402
    bce,
    fit_group_threshold,
    fit_temperature,
    sigmoid,
)
from canvasagent.verifier.dataset import (  # noqa: E402
    VerifierDataset,
    collate_verifier_batch,
)
from canvasagent.verifier.model import (  # noqa: E402
    VerifierConfig,
    VisualVerifier,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def make_scheduler(
    optimizer: AdamW,
    *,
    warmup_steps: int,
    total_steps: int,
) -> LambdaLR:
    def schedule(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = max(
            0.0,
            min(
                1.0,
                (step - warmup_steps) / max(1, total_steps - warmup_steps),
            ),
        )
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, schedule)


def verifier_loss(
    outputs: dict[str, torch.Tensor],
    labels: torch.Tensor,
    masks: torch.Tensor,
    kind_indices: torch.Tensor,
    *,
    kind_weights: torch.Tensor,
    negative_loss_weight: float,
    localization_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logits = outputs["logits"]
    bce = F.binary_cross_entropy_with_logits(
        logits,
        labels,
        reduction="none",
    )
    label_weights = torch.where(
        labels > 0.5,
        torch.ones_like(labels),
        torch.full_like(labels, negative_loss_weight),
    )
    weights = label_weights * kind_weights[kind_indices]
    classification_loss = (bce * weights).sum() / weights.sum().clamp_min(1.0)

    attention = outputs["attention"].flatten(1).clamp_min(1e-8)
    target = masks / masks.sum(dim=1, keepdim=True).clamp_min(1.0)
    localization_loss = -(target * torch.log(attention)).sum(dim=1).mean()
    total = classification_loss + localization_weight * localization_loss
    return total, classification_loss, localization_loss


@torch.inference_mode()
def evaluate_loss(
    model: VisualVerifier,
    loader: DataLoader,
    device: torch.device,
    *,
    kind_weights: torch.Tensor,
    negative_loss_weight: float,
    localization_weight: float,
) -> tuple[float, float, float]:
    model.eval()
    totals = [0.0, 0.0, 0.0]
    batches = 0
    for batch in loader:
        outputs = model(
            batch["images"].to(device),
            batch["text_ids"].to(device),
            batch["text_mask"].to(device),
            batch["constraint_features"].to(device),
            batch["constraint_owner"].to(device),
        )
        losses = verifier_loss(
            outputs,
            batch["labels"].to(device),
            batch["masks"].to(device),
            batch["kind_indices"].to(device),
            kind_weights=kind_weights,
            negative_loss_weight=negative_loss_weight,
            localization_weight=localization_weight,
        )
        for index, loss in enumerate(losses):
            totals[index] += float(loss.item())
        batches += 1
    return (
        totals[0] / batches,
        totals[1] / batches,
        totals[2] / batches,
    )


def save_checkpoint(
    path: Path,
    *,
    model: VisualVerifier,
    vocabulary: Vocabulary,
    epoch: int,
    validation_loss: float,
    training_config: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": "1",
            "model_config": model.config.to_dict(),
            "vocabulary": vocabulary.to_dict(),
            "model_state": model.state_dict(),
            "epoch": epoch,
            "validation_loss": validation_loss,
            "training_config": training_config,
        },
        path,
    )


@torch.inference_mode()
def collect_validation_logits(
    model: VisualVerifier,
    loader: DataLoader,
    device: torch.device,
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[np.ndarray],
    list[np.ndarray],
]:
    model.eval()
    logits = []
    labels = []
    sample_logits: list[np.ndarray] = []
    sample_labels: list[np.ndarray] = []
    for batch in loader:
        outputs = model(
            batch["images"].to(device),
            batch["text_ids"].to(device),
            batch["text_mask"].to(device),
            batch["constraint_features"].to(device),
            batch["constraint_owner"].to(device),
        )
        logits.append(outputs["logits"].cpu().numpy())
        labels.append(batch["labels"].numpy())
        owner = [int(value) for value in batch["constraint_owner"].tolist()]
        for row in range(len(batch["sample_ids"])):
            indices = [index for index, value in enumerate(owner) if value == row]
            sample_logits.append(outputs["logits"].cpu().numpy()[indices])
            sample_labels.append(batch["labels"].numpy()[indices])
    return (
        np.concatenate(logits),
        np.concatenate(labels),
        sample_logits,
        sample_labels,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "verifier.json",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--max-train-records", type=int)
    parser.add_argument("--max-validation-records", type=int)
    parser.add_argument("--max-steps-per-epoch", type=int)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    data_config = config["data"]
    model_values = config["model"]
    training_config = config["training"]
    if args.epochs is not None:
        training_config["epochs"] = args.epochs
    if args.learning_rate is not None:
        training_config["learning_rate"] = args.learning_rate
    if args.max_train_records is not None:
        training_config["max_train_records"] = args.max_train_records
    if args.max_validation_records is not None:
        training_config["max_validation_records"] = args.max_validation_records

    set_seed(int(training_config["seed"]))
    torch.set_num_threads(int(training_config["num_threads"]))
    device = choose_device(args.device)
    print(f"device: {device}")

    train_records = read_jsonl(ROOT / data_config["train_path"])
    validation_records = read_jsonl(ROOT / data_config["validation_path"])
    if training_config.get("max_train_records"):
        train_records = train_records[: int(training_config["max_train_records"])]
    if training_config.get("max_validation_records"):
        validation_records = validation_records[
            : int(training_config["max_validation_records"])
        ]
    vocabulary = build_vocabulary(train_records)

    train_dataset = VerifierDataset(
        train_records,
        vocabulary,
        split_seed=7506001,
        image_size=int(model_values["image_size"]),
        max_text_len=int(model_values["max_text_len"]),
        include_negative=True,
    )
    validation_dataset = VerifierDataset(
        validation_records,
        vocabulary,
        split_seed=7506002,
        image_size=int(model_values["image_size"]),
        max_text_len=int(model_values["max_text_len"]),
        include_negative=True,
    )
    collate = lambda examples: collate_verifier_batch(
        examples,
        pad_id=vocabulary.pad_id,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(training_config["batch_size"]),
        shuffle=True,
        num_workers=int(training_config["num_workers"]),
        collate_fn=collate,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=int(training_config["batch_size"]),
        shuffle=False,
        num_workers=int(training_config["num_workers"]),
        collate_fn=collate,
    )

    conv_channels = [int(value) for value in model_values["conv_channels"]]
    model_config = VerifierConfig(
        vocab_size=len(vocabulary),
        pad_token_id=vocabulary.pad_id,
        constraint_feature_dim=int(config["model"].get("constraint_feature_dim", 46)),
        max_text_len=int(model_values["max_text_len"]),
        image_size=int(model_values["image_size"]),
        d_model=int(model_values["d_model"]),
        n_heads=int(model_values["n_heads"]),
        text_layers=int(model_values["text_layers"]),
        d_ff=int(model_values["d_ff"]),
        conv_channels=(conv_channels[0], conv_channels[1], conv_channels[2]),
        dropout=float(model_values["dropout"]),
    )
    model = VisualVerifier(model_config).to(device)
    resumed_from = None
    resumed_loss = float("inf")
    if args.resume is not None:
        resume_path = args.resume.resolve()
        resume_payload = torch.load(
            resume_path,
            map_location=device,
            weights_only=True,
        )
        resume_vocab = Vocabulary.from_dict(resume_payload["vocabulary"])
        if resume_vocab.tokens != vocabulary.tokens:
            raise ValueError("resume checkpoint vocabulary does not match data")
        resume_config = VerifierConfig.from_dict(resume_payload["model_config"])
        if resume_config != model_config:
            raise ValueError("resume checkpoint model config does not match")
        model.load_state_dict(resume_payload["model_state"])
        resumed_loss = float(resume_payload["validation_loss"])
        try:
            resumed_from = resume_path.relative_to(ROOT).as_posix()
        except ValueError:
            resumed_from = str(resume_path)
        print(
            f"resumed from {resumed_from} "
            f"(epoch {resume_payload['epoch']}, "
            f"val_loss {resumed_loss:.4f})"
        )
    print(f"vocabulary: {len(vocabulary)}")
    print(f"parameters: {model.parameter_count():,}")
    print(f"train samples: {len(train_dataset)}")
    print(f"validation samples: {len(validation_dataset)}")

    optimizer = AdamW(
        model.parameters(),
        lr=float(training_config["learning_rate"]),
        weight_decay=float(training_config["weight_decay"]),
    )
    steps_per_epoch = min(
        len(train_loader),
        (
            args.max_steps_per_epoch
            if args.max_steps_per_epoch is not None
            else len(train_loader)
        ),
    )
    scheduler = make_scheduler(
        optimizer,
        warmup_steps=int(training_config["warmup_steps"]),
        total_steps=steps_per_epoch * int(training_config["epochs"]),
    )
    kind_weights = torch.tensor(
        training_config["kind_weights"],
        dtype=torch.float32,
        device=device,
    )

    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else ROOT / data_config["output_dir"]
    )
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    vocabulary.save(output_dir / "vocabulary.json")

    history: list[dict[str, Any]] = []
    best_loss = resumed_loss
    global_step = 0
    started = time.perf_counter()
    for epoch in range(1, int(training_config["epochs"]) + 1):
        model.train()
        epoch_totals = [0.0, 0.0, 0.0]
        epoch_batches = 0
        for batch_index, batch in enumerate(train_loader):
            if (
                args.max_steps_per_epoch is not None
                and batch_index >= args.max_steps_per_epoch
            ):
                break
            outputs = model(
                batch["images"].to(device),
                batch["text_ids"].to(device),
                batch["text_mask"].to(device),
                batch["constraint_features"].to(device),
                batch["constraint_owner"].to(device),
            )
            losses = verifier_loss(
                outputs,
                batch["labels"].to(device),
                batch["masks"].to(device),
                batch["kind_indices"].to(device),
                kind_weights=kind_weights,
                negative_loss_weight=float(training_config["negative_loss_weight"]),
                localization_weight=float(training_config["localization_weight"]),
            )
            optimizer.zero_grad(set_to_none=True)
            losses[0].backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=float(training_config["gradient_clip"]),
            )
            optimizer.step()
            scheduler.step()
            for index, loss in enumerate(losses):
                epoch_totals[index] += float(loss.item())
            epoch_batches += 1
            global_step += 1
            if global_step % int(training_config["log_every"]) == 0:
                average = epoch_totals[0] / epoch_batches
                print(
                    f"epoch={epoch} step={global_step} loss={average:.4f} "
                    f"lr={scheduler.get_last_lr()[0]:.6f}"
                )

        train_losses = [value / epoch_batches for value in epoch_totals]
        validation_losses = evaluate_loss(
            model,
            validation_loader,
            device,
            kind_weights=kind_weights,
            negative_loss_weight=float(training_config["negative_loss_weight"]),
            localization_weight=float(training_config["localization_weight"]),
        )
        elapsed = time.perf_counter() - started
        row = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": train_losses[0],
            "train_classification_loss": train_losses[1],
            "train_localization_loss": train_losses[2],
            "validation_loss": validation_losses[0],
            "validation_classification_loss": validation_losses[1],
            "validation_localization_loss": validation_losses[2],
            "elapsed_seconds": elapsed,
        }
        history.append(row)
        print(
            f"epoch={epoch} train_loss={train_losses[0]:.4f} "
            f"val_loss={validation_losses[0]:.4f} elapsed={elapsed:.1f}s"
        )
        checkpoint_args = {
            "model": model,
            "vocabulary": vocabulary,
            "epoch": epoch,
            "validation_loss": validation_losses[0],
            "training_config": training_config,
        }
        save_checkpoint(output_dir / "last.pt", **checkpoint_args)
        if validation_losses[0] < best_loss:
            best_loss = validation_losses[0]
            save_checkpoint(output_dir / "best.pt", **checkpoint_args)

    checkpoint = torch.load(
        output_dir / "best.pt",
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(checkpoint["model_state"])
    (
        validation_logits,
        validation_labels,
        validation_sample_logits,
        validation_sample_labels,
    ) = collect_validation_logits(
        model,
        validation_loader,
        device,
    )
    temperature, calibrated_bce = fit_temperature(
        validation_logits,
        validation_labels,
    )
    threshold, balanced_accuracy = fit_group_threshold(
        validation_sample_logits,
        validation_sample_labels,
        temperature=temperature,
    )
    calibration = {
        "temperature": temperature,
        "threshold": threshold,
        "sample_balanced_accuracy": balanced_accuracy,
        "validation_bce_uncalibrated": bce(
            validation_logits,
            validation_labels,
        ),
        "validation_bce_calibrated": calibrated_bce,
    }
    (output_dir / "calibration.json").write_text(
        json.dumps(calibration, indent=2) + "\n",
        encoding="utf-8",
    )
    summary = {
        "status": "complete",
        "device": str(device),
        "parameter_count": model.parameter_count(),
        "vocabulary_size": len(vocabulary),
        "train_records": len(train_records),
        "validation_records": len(validation_records),
        "train_samples": len(train_dataset),
        "validation_samples": len(validation_dataset),
        "epochs": int(training_config["epochs"]),
        "best_validation_loss": best_loss,
        "elapsed_seconds": time.perf_counter() - started,
        "model_config": model_config.to_dict(),
        "training_config": training_config,
        "resumed_from": resumed_from,
        "calibration": calibration,
        "history": history,
        "checkpoint_best": (output_dir / "best.pt").relative_to(ROOT).as_posix(),
        "checkpoint_last": (output_dir / "last.pt").relative_to(ROOT).as_posix(),
    }
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"best validation loss: {best_loss:.4f}; " f"temperature: {temperature:.4f}")


if __name__ == "__main__":
    main()

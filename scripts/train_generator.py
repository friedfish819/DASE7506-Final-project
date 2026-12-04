"""Train Member A's instruction-conditioned program generator on CPU or GPU."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from canvasagent.models.decoder import (
    DecoderTransformer,
    TransformerConfig,
)  # noqa: E402
from canvasagent.training.dataset import (  # noqa: E402
    GeneratorDataset,
    build_vocabulary,
    collate_generator_batch,
    read_jsonl,
)

# The repository-root import is intentionally after sys.path setup.
from canvasagent.language.text_tokenizer import Vocabulary  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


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


def weighted_language_model_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    token_weights: torch.Tensor,
    *,
    label_smoothing: float,
) -> torch.Tensor:
    token_loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        labels.reshape(-1),
        ignore_index=-100,
        label_smoothing=label_smoothing,
        reduction="none",
    ).reshape_as(labels)
    mask = labels != -100
    weights = token_weights * mask
    return (token_loss * weights).sum() / weights.sum().clamp_min(1.0)


@torch.inference_mode()
def evaluate_loss(
    model: DecoderTransformer,
    loader: DataLoader,
    loss_function: nn.Module,
    device: torch.device,
    label_smoothing: float,
    max_batches: int | None = None,
) -> float:
    model.eval()
    total_loss = 0.0
    batches = 0
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        token_weights = batch["token_weights"].to(device)
        logits = model(input_ids, attention_mask)
        loss = weighted_language_model_loss(
            logits,
            labels,
            token_weights,
            label_smoothing=label_smoothing,
        )
        total_loss += float(loss.item())
        batches += 1
    if not batches:
        raise RuntimeError("validation loader produced no batches")
    return total_loss / batches


def save_checkpoint(
    path: Path,
    *,
    model: DecoderTransformer,
    vocabulary: Vocabulary,
    epoch: int,
    val_loss: float,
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
            "val_loss": val_loss,
            "training_config": training_config,
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "generator.json",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-validation-samples", type=int)
    parser.add_argument("--max-steps-per-epoch", type=int)
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    data_config = config["data"]
    model_config_values = config["model"]
    training_config = config["training"]
    if args.epochs is not None:
        training_config["epochs"] = args.epochs
    if args.learning_rate is not None:
        training_config["learning_rate"] = args.learning_rate
    if args.max_train_samples is not None:
        training_config["max_train_samples"] = args.max_train_samples
    if args.max_validation_samples is not None:
        training_config["max_validation_samples"] = args.max_validation_samples

    set_seed(int(training_config["seed"]))
    torch.set_num_threads(int(training_config["num_threads"]))
    device = choose_device(args.device)
    print(f"device: {device}")

    train_records = read_jsonl(ROOT / data_config["train_path"])
    validation_records = read_jsonl(ROOT / data_config["validation_path"])
    if training_config.get("max_train_samples"):
        train_records = train_records[: int(training_config["max_train_samples"])]
    if training_config.get("max_validation_samples"):
        validation_records = validation_records[
            : int(training_config["max_validation_samples"])
        ]

    vocabulary = build_vocabulary(train_records)
    max_seq_len = int(model_config_values["max_seq_len"])
    train_dataset = GeneratorDataset(
        train_records,
        vocabulary,
        max_seq_len=max_seq_len,
        connection_loss_weight=float(training_config["connection_loss_weight"]),
    )
    validation_dataset = GeneratorDataset(
        validation_records,
        vocabulary,
        max_seq_len=max_seq_len,
        connection_loss_weight=float(training_config["connection_loss_weight"]),
    )
    collate = lambda examples: collate_generator_batch(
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

    model_config = TransformerConfig(
        vocab_size=len(vocabulary),
        max_seq_len=max_seq_len,
        d_model=int(model_config_values["d_model"]),
        n_heads=int(model_config_values["n_heads"]),
        n_layers=int(model_config_values["n_layers"]),
        d_ff=int(model_config_values["d_ff"]),
        dropout=float(model_config_values["dropout"]),
        tie_embeddings=bool(model_config_values["tie_embeddings"]),
    )
    model = DecoderTransformer(model_config).to(device)
    resumed_from = None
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
        resume_model_config = TransformerConfig.from_dict(
            resume_payload["model_config"]
        )
        if resume_model_config != model_config:
            raise ValueError("resume checkpoint model config does not match")
        model.load_state_dict(resume_payload["model_state"])
        try:
            resumed_from = resume_path.relative_to(ROOT).as_posix()
        except ValueError:
            resumed_from = str(resume_path)
        print(
            f"resumed from {resumed_from} "
            f"(epoch {resume_payload['epoch']}, "
            f"val_loss {resume_payload['val_loss']:.4f})"
        )
    parameter_count = model.parameter_count()
    print(f"vocabulary: {len(vocabulary)} tokens")
    print(f"parameters: {parameter_count:,}")

    loss_function = nn.CrossEntropyLoss(
        ignore_index=-100,
        label_smoothing=float(training_config["label_smoothing"]),
    )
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
    total_steps = steps_per_epoch * int(training_config["epochs"])
    scheduler = make_scheduler(
        optimizer,
        warmup_steps=int(training_config["warmup_steps"]),
        total_steps=total_steps,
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
    best_loss = float("inf")
    if args.resume is not None:
        previous_weight = float(
            resume_payload["training_config"].get(
                "connection_loss_weight",
                1.0,
            )
        )
        current_weight = float(training_config.get("connection_loss_weight", 1.0))
        if previous_weight == current_weight:
            best_loss = float(resume_payload["val_loss"])
    global_step = 0
    start_time = time.perf_counter()

    for epoch in range(1, int(training_config["epochs"]) + 1):
        model.train()
        epoch_loss = 0.0
        epoch_batches = 0
        for batch_index, batch in enumerate(train_loader):
            if (
                args.max_steps_per_epoch is not None
                and batch_index >= args.max_steps_per_epoch
            ):
                break
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            token_weights = batch["token_weights"].to(device)
            logits = model(input_ids, attention_mask)
            loss = weighted_language_model_loss(
                logits,
                labels,
                token_weights,
                label_smoothing=float(loss_function.label_smoothing),
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=float(training_config["gradient_clip"]),
            )
            optimizer.step()
            scheduler.step()
            epoch_loss += float(loss.item())
            epoch_batches += 1
            global_step += 1
            if global_step % int(training_config["log_every"]) == 0:
                print(
                    f"epoch={epoch} step={global_step} "
                    f"loss={epoch_loss / epoch_batches:.4f} "
                    f"lr={scheduler.get_last_lr()[0]:.6f}"
                )

        train_loss = epoch_loss / max(1, epoch_batches)
        validation_loss = evaluate_loss(
            model,
            validation_loader,
            loss_function,
            device,
            label_smoothing=float(training_config["label_smoothing"]),
        )
        elapsed = time.perf_counter() - start_time
        row = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "learning_rate": scheduler.get_last_lr()[0],
            "elapsed_seconds": elapsed,
        }
        history.append(row)
        print(
            f"epoch={epoch} train_loss={train_loss:.4f} "
            f"validation_loss={validation_loss:.4f} "
            f"elapsed={elapsed:.1f}s"
        )
        checkpoint_args = {
            "model": model,
            "vocabulary": vocabulary,
            "epoch": epoch,
            "val_loss": validation_loss,
            "training_config": training_config,
        }
        save_checkpoint(output_dir / "last.pt", **checkpoint_args)
        if validation_loss < best_loss:
            best_loss = validation_loss
            save_checkpoint(output_dir / "best.pt", **checkpoint_args)

    summary = {
        "status": "complete",
        "device": str(device),
        "parameter_count": parameter_count,
        "vocabulary_size": len(vocabulary),
        "train_records": len(train_records),
        "validation_records": len(validation_records),
        "epochs": int(training_config["epochs"]),
        "best_validation_loss": best_loss,
        "elapsed_seconds": time.perf_counter() - start_time,
        "model_config": model_config.to_dict(),
        "training_config": training_config,
        "resumed_from": resumed_from,
        "history": history,
        "checkpoint_best": str((output_dir / "best.pt").relative_to(ROOT)),
        "checkpoint_last": str((output_dir / "last.pt").relative_to(ROOT)),
    }
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"best validation loss: {best_loss:.4f}; "
        f"checkpoint: {output_dir / 'best.pt'}"
    )


if __name__ == "__main__":
    main()

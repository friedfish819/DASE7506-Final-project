"""Dataset construction for instruction-conditioned DSL generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import torch
from torch.utils.data import Dataset

from canvasagent.language.text_tokenizer import Vocabulary


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def build_vocabulary(records: Sequence[dict[str, Any]]) -> Vocabulary:
    return Vocabulary.build(record["instruction"] for record in records)


class GeneratorDataset(Dataset):
    def __init__(
        self,
        records: Sequence[dict[str, Any]],
        vocabulary: Vocabulary,
        max_seq_len: int,
        connection_loss_weight: float = 1.0,
    ):
        self.records = records
        self.vocabulary = vocabulary
        self.max_seq_len = max_seq_len
        self.connection_loss_weight = connection_loss_weight

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        record = self.records[index]
        prompt = (
            [self.vocabulary.bos_id]
            + self.vocabulary.encode_text(record["instruction"])
            + [self.vocabulary.sep_id]
        )
        target_tokens = list(record["tokens"])
        if target_tokens and target_tokens[0] == "<BOS>":
            target_tokens = target_tokens[1:]
        target = self.vocabulary.encode_tokens(target_tokens)
        sequence = prompt + target
        if len(sequence) > self.max_seq_len:
            raise ValueError(
                f"example {record['case_id']} has length {len(sequence)}, "
                f"above max_seq_len={self.max_seq_len}"
            )
        input_ids = torch.tensor(sequence[:-1], dtype=torch.long)
        labels = torch.tensor(sequence[1:], dtype=torch.long)
        target_weights: list[float] = []
        seen_connect = False
        for token in target_tokens:
            seen_connect = seen_connect or token == "CONNECT"
            if token == "<EOS>":
                target_weights.append(1.0)
            elif seen_connect:
                target_weights.append(self.connection_loss_weight)
            else:
                target_weights.append(1.0)
        token_weights = torch.tensor(
            [0.0] * (len(prompt) - 1) + target_weights,
            dtype=torch.float32,
        )
        labels[: len(prompt) - 1] = -100
        return {
            "input_ids": input_ids,
            "labels": labels,
            "token_weights": token_weights,
            "prompt_length": torch.tensor(len(prompt), dtype=torch.long),
        }


def collate_generator_batch(
    examples: Sequence[dict[str, torch.Tensor]],
    *,
    pad_id: int,
) -> dict[str, torch.Tensor]:
    max_length = max(int(example["input_ids"].numel()) for example in examples)
    batch_size = len(examples)
    input_ids = torch.full(
        (batch_size, max_length),
        pad_id,
        dtype=torch.long,
    )
    attention_mask = torch.zeros(
        (batch_size, max_length),
        dtype=torch.bool,
    )
    labels = torch.full(
        (batch_size, max_length),
        -100,
        dtype=torch.long,
    )
    token_weights = torch.zeros(
        (batch_size, max_length),
        dtype=torch.float32,
    )
    prompt_lengths = torch.stack([example["prompt_length"] for example in examples])
    for row, example in enumerate(examples):
        length = int(example["input_ids"].numel())
        input_ids[row, :length] = example["input_ids"]
        labels[row, :length] = example["labels"]
        token_weights[row, :length] = example["token_weights"]
        attention_mask[row, :length] = True
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "token_weights": token_weights,
        "prompt_length": prompt_lengths,
    }

"""In-memory verifier examples with deterministic positive/negative variants."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from canvasagent.data.constraints import evaluate_constraints
from canvasagent.language.text_tokenizer import Vocabulary
from canvasagent.schema import Program
from canvasagent.verifier.constraint_features import (
    CONSTRAINT_KIND_ORDER,
    constraints_to_feature_matrix,
    constraint_localization_mask,
)
from canvasagent.verifier.perturbations import perturb_program
from canvasagent.vision.raster import image_to_tensor, render_rgb


class VerifierDataset(Dataset):
    def __init__(
        self,
        records: Sequence[dict[str, Any]],
        vocabulary: Vocabulary,
        *,
        split_seed: int,
        image_size: int = 72,
        max_text_len: int = 160,
        include_negative: bool = True,
    ):
        self.records = records
        self.vocabulary = vocabulary
        self.split_seed = split_seed
        self.image_size = image_size
        self.max_text_len = max_text_len
        self.include_negative = include_negative

    def __len__(self) -> int:
        return len(self.records) * (2 if self.include_negative else 1)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if self.include_negative:
            record_index = index // 2
            is_negative = index % 2 == 1
        else:
            record_index = index
            is_negative = False
        record = self.records[record_index]
        target_program = Program.from_dict(record["program"])
        current_program = target_program
        changed_kind = None
        if is_negative:
            perturbation = perturb_program(
                target_program,
                record["constraints"],
                seed=self.split_seed + record_index * 7919 + 17,
            )
            current_program = perturbation.program
            changed_kind = perturbation.changed_kind

        text_tokens = (
            [self.vocabulary.bos_id]
            + self.vocabulary.encode_text(record["instruction"])
            + [self.vocabulary.eos_id]
        )
        if len(text_tokens) > self.max_text_len:
            raise ValueError(
                f"{record['case_id']} text length {len(text_tokens)} exceeds "
                f"{self.max_text_len}"
            )

        labels = []
        masks = []
        kind_indices = []
        checks = evaluate_constraints(current_program, record["constraints"])
        features = constraints_to_feature_matrix(record["constraints"])
        for constraint, check in zip(
            record["constraints"],
            checks,
            strict=True,
        ):
            labels.append(check.satisfied)
            masks.append(
                constraint_localization_mask(
                    constraint,
                    target_program,
                ).reshape(-1)
            )
            kind_indices.append(CONSTRAINT_KIND_ORDER.index(str(constraint["kind"])))

        image = render_rgb(current_program, size=self.image_size)
        return {
            "image": image_to_tensor(image),
            "text_ids": torch.tensor(text_tokens, dtype=torch.long),
            "constraint_features": torch.from_numpy(features),
            "labels": torch.tensor(labels, dtype=torch.float32),
            "masks": torch.from_numpy(np.array(masks, dtype=np.float32)),
            "kind_indices": torch.tensor(kind_indices, dtype=torch.long),
            "constraint_ids": [
                str(constraint["constraint_id"]) for constraint in record["constraints"]
            ],
            "sample_id": f"{record['case_id']}:{'neg' if is_negative else 'pos'}",
            "case_id": record["case_id"],
            "is_negative": is_negative,
            "changed_kind": changed_kind,
            "current_program": current_program,
        }


def collate_verifier_batch(
    examples: Sequence[dict[str, Any]],
    *,
    pad_id: int,
) -> dict[str, Any]:
    max_text = max(int(example["text_ids"].numel()) for example in examples)
    batch_size = len(examples)
    text_ids = torch.full(
        (batch_size, max_text),
        pad_id,
        dtype=torch.long,
    )
    text_mask = torch.zeros(
        (batch_size, max_text),
        dtype=torch.bool,
    )
    for row, example in enumerate(examples):
        length = int(example["text_ids"].numel())
        text_ids[row, :length] = example["text_ids"]
        text_mask[row, :length] = True

    owner: list[int] = []
    features = []
    labels = []
    masks = []
    kind_indices = []
    constraint_ids: list[str] = []
    for row, example in enumerate(examples):
        count = int(example["constraint_features"].shape[0])
        owner.extend([row] * count)
        features.append(example["constraint_features"])
        labels.append(example["labels"])
        masks.append(example["masks"])
        kind_indices.append(example["kind_indices"])
        constraint_ids.extend(example["constraint_ids"])

    return {
        "images": torch.stack([example["image"] for example in examples]),
        "text_ids": text_ids,
        "text_mask": text_mask,
        "constraint_features": torch.cat(features, dim=0),
        "constraint_owner": torch.tensor(owner, dtype=torch.long),
        "labels": torch.cat(labels, dim=0),
        "masks": torch.cat(masks, dim=0),
        "kind_indices": torch.cat(kind_indices, dim=0),
        "constraint_ids": constraint_ids,
        "sample_ids": [example["sample_id"] for example in examples],
        "case_ids": [example["case_id"] for example in examples],
        "is_negative": torch.tensor(
            [example["is_negative"] for example in examples],
            dtype=torch.bool,
        ),
        "changed_kinds": [example["changed_kind"] for example in examples],
        "current_programs": [example["current_program"] for example in examples],
    }

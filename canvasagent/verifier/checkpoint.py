"""Checkpoint helpers shared by verifier evaluation and visualization."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from canvasagent.language.text_tokenizer import Vocabulary
from canvasagent.verifier.model import VerifierConfig, VisualVerifier


def load_verifier_checkpoint(
    path: str | Path,
    *,
    device: torch.device | str = "cpu",
) -> tuple[VisualVerifier, Vocabulary, dict[str, Any]]:
    checkpoint = torch.load(
        Path(path),
        map_location=device,
        weights_only=True,
    )
    vocabulary = Vocabulary.from_dict(checkpoint["vocabulary"])
    config = VerifierConfig.from_dict(checkpoint["model_config"])
    model = VisualVerifier(config)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return model, vocabulary, checkpoint

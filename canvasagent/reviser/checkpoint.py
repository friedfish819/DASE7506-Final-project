"""Checkpoint loader for the learned revision policy."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from canvasagent.reviser.model import RevisionPolicy, RevisionPolicyConfig


def load_reviser_checkpoint(
    path: str | Path,
    *,
    device: torch.device | str = "cpu",
) -> tuple[RevisionPolicy, dict[str, Any]]:
    checkpoint = torch.load(
        Path(path),
        map_location=device,
        weights_only=True,
    )
    config = RevisionPolicyConfig.from_dict(checkpoint["model_config"])
    model = RevisionPolicy(config)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return model, checkpoint

"""Learned candidate scorer for constraint-guided program revision."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from torch import nn

from canvasagent.reviser.features import (
    ACTION_FEATURE_DIM,
    CONTEXT_FEATURE_DIM,
)


@dataclass(frozen=True)
class RevisionPolicyConfig:
    context_dim: int = CONTEXT_FEATURE_DIM
    action_dim: int = ACTION_FEATURE_DIM
    hidden_dim: int = 128
    dropout: float = 0.1

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> "RevisionPolicyConfig":
        return cls(**value)


class RevisionPolicy(nn.Module):
    def __init__(self, config: RevisionPolicyConfig):
        super().__init__()
        self.config = config
        input_dim = config.context_dim + config.action_dim
        self.network = nn.Sequential(
            nn.Linear(input_dim, config.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(config.hidden_dim),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, 1),
        )

    def forward(self, features):
        return self.network(features).squeeze(-1)

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

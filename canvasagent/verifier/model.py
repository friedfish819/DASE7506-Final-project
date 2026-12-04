"""Small text-image verifier with constraint-conditioned image attention."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn


@dataclass(frozen=True)
class VerifierConfig:
    vocab_size: int
    pad_token_id: int
    constraint_feature_dim: int = 48
    max_text_len: int = 160
    image_size: int = 72
    d_model: int = 64
    n_heads: int = 4
    text_layers: int = 2
    d_ff: int = 128
    conv_channels: tuple[int, int, int] = (32, 64, 96)
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.image_size % 8:
            raise ValueError("image_size must be divisible by 8 for 9x9 attention")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    def to_dict(self) -> dict:
        value = asdict(self)
        value["conv_channels"] = list(self.conv_channels)
        return value

    @classmethod
    def from_dict(cls, value: dict) -> "VerifierConfig":
        payload = dict(value)
        payload["conv_channels"] = tuple(payload["conv_channels"])
        return cls(**payload)


class TextEncoder(nn.Module):
    def __init__(self, config: VerifierConfig):
        super().__init__()
        self.token_embedding = nn.Embedding(
            config.vocab_size,
            config.d_model,
            padding_idx=config.pad_token_id,
        )
        self.position_embedding = nn.Embedding(
            config.max_text_len,
            config.d_model,
        )
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.d_ff,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=config.text_layers)
        self.norm = nn.LayerNorm(config.d_model)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        x = self.token_embedding(input_ids) + self.position_embedding(
            positions
        ).unsqueeze(0)
        x = self.encoder(x, src_key_padding_mask=~attention_mask)
        x = self.norm(x)
        weights = attention_mask.float().unsqueeze(-1)
        return (x * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


class ImageEncoder(nn.Module):
    def __init__(self, config: VerifierConfig):
        super().__init__()
        c1, c2, c3 = config.conv_channels
        self.network = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(c1),
            nn.GELU(),
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(c2),
            nn.GELU(),
            nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(c3),
            nn.GELU(),
        )
        self.channels = c3

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.network(images)


class VisualVerifier(nn.Module):
    def __init__(self, config: VerifierConfig):
        super().__init__()
        self.config = config
        self.text_encoder = TextEncoder(config)
        self.image_encoder = ImageEncoder(config)
        self.image_projection = nn.Linear(
            config.conv_channels[-1],
            config.d_model,
        )
        self.constraint_projection = nn.Sequential(
            nn.Linear(config.constraint_feature_dim, config.d_model),
            nn.GELU(),
            nn.Linear(config.d_model, config.d_model),
        )
        self.text_projection = nn.Linear(config.d_model, config.d_model)
        self.classifier = nn.Sequential(
            nn.Linear(config.d_model * 6, config.d_model),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_model, 1),
        )
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        images: torch.Tensor,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        constraint_features: torch.Tensor,
        constraint_owner: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        text_global = self.text_encoder(text_ids, text_mask)
        image_map = self.image_encoder(images)
        batch, channels, height, width = image_map.shape
        image_tokens = self.image_projection(image_map.flatten(2).transpose(1, 2))
        image_global = image_tokens.mean(dim=1)

        constraint_embedding = self.constraint_projection(constraint_features)
        constraint_embedding = constraint_embedding + self.text_projection(
            text_global[constraint_owner]
        )
        query_image = image_tokens[constraint_owner]
        scores = torch.einsum(
            "cd,cpd->cp",
            constraint_embedding,
            query_image,
        ) / math.sqrt(self.config.d_model)
        attention = torch.softmax(scores, dim=-1)
        attended = torch.einsum("cp,cpd->cd", attention, query_image)
        spatial_map = image_tokens.reshape(
            batch,
            height,
            width,
            self.config.d_model,
        )[constraint_owner]
        primary_present = constraint_features[:, 7:12].sum(dim=1) > 0.5
        secondary_present = constraint_features[:, 12:17].sum(dim=1) > 0.5
        primary_x = torch.round(constraint_features[:, 41] * 8).long().clamp(0, 8)
        primary_y = torch.round(constraint_features[:, 42] * 8).long().clamp(0, 8)
        secondary_x = torch.round(constraint_features[:, 46] * 8).long().clamp(0, 8)
        secondary_y = torch.round(constraint_features[:, 47] * 8).long().clamp(0, 8)
        rows = torch.arange(spatial_map.shape[0], device=spatial_map.device)
        primary_local = spatial_map[rows, primary_y, primary_x]
        secondary_local = spatial_map[rows, secondary_y, secondary_x]
        primary_local = primary_local * primary_present[:, None]
        secondary_local = secondary_local * secondary_present[:, None]
        fused = torch.cat(
            [
                constraint_embedding,
                attended,
                image_global[constraint_owner],
                text_global[constraint_owner],
                primary_local,
                secondary_local,
            ],
            dim=-1,
        )
        logits = self.classifier(fused).squeeze(-1)
        attention_map = attention.reshape(
            -1,
            1,
            height,
            width,
        )
        return {
            "logits": logits,
            "attention": attention_map,
        }

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

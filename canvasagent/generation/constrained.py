"""Tokenizer-level grammar constraints for the drawing DSL."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import torch

from canvasagent.dsl.constants import (
    ADD,
    BOS,
    CONNECT,
    CONNECTION_COLORS,
    CONNECTION_STYLES,
    EOS,
    OBJECT_COLORS,
    SHAPES,
)
from canvasagent.dsl.parser import parse_tokens
from canvasagent.language.text_tokenizer import Vocabulary
from canvasagent.models.decoder import DecoderTransformer, TransformerConfig
from canvasagent.schema import Program


@dataclass(frozen=True)
class GenerationResult:
    tokens: tuple[str, ...]
    program: Program | None
    valid: bool
    errors: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "tokens": list(self.tokens),
            "program": (self.program.to_dict() if self.program is not None else None),
            "valid": self.valid,
            "errors": list(self.errors),
        }


@dataclass
class GrammarState:
    object_count: int = 0
    connection_count: int = 0
    operation: str | None = None
    field_index: int = 0
    source_index: int | None = None
    started_connections: bool = False
    complete: bool = False
    used_pairs: set[tuple[int, int]] = field(default_factory=set)

    @classmethod
    def from_tokens(cls, tokens: Iterable[str]) -> "GrammarState":
        state = cls()
        for token in tokens:
            if not state.accepts(token):
                raise ValueError(f"token {token!r} is invalid in grammar state")
            state.advance(token)
        return state

    def accepts(self, token: str) -> bool:
        return token in self.valid_tokens()

    def valid_tokens(
        self,
        required_object_sizes: tuple[int, ...] | None = None,
    ) -> set[str]:
        if self.complete:
            return set()
        if self.operation == ADD:
            allowed = (
                set(SHAPES)
                if self.field_index == 1
                else (
                    set(OBJECT_COLORS)
                    if self.field_index == 2
                    else (
                        {str(value) for value in range(9)}
                        if self.field_index in {3, 4}
                        else {"1", "2", "3"} if self.field_index == 5 else set()
                    )
                )
            )
            if (
                self.field_index == 5
                and required_object_sizes is not None
                and self.object_count < len(required_object_sizes)
            ):
                required_size = required_object_sizes[self.object_count]
                if required_size not in {1, 2, 3}:
                    raise ValueError("required object sizes must be in [1, 3]")
                allowed = {str(required_size)}
            return allowed
        if self.operation == CONNECT:
            if self.field_index == 1:
                sources = set()
                for source in range(self.object_count):
                    if any(
                        (min(source, target), max(source, target))
                        not in self.used_pairs
                        for target in range(self.object_count)
                        if target != source
                    ):
                        sources.add(str(source))
                return sources
            if self.field_index == 2:
                targets = {
                    str(index)
                    for index in range(self.object_count)
                    if self.source_index is not None and index != self.source_index
                }
                targets = {
                    token
                    for token in targets
                    if self._pair_key(int(token)) not in self.used_pairs
                }
                return targets
            if self.field_index == 3:
                return set(CONNECTION_COLORS)
            if self.field_index == 4:
                return set(CONNECTION_STYLES)
            return set()

        options: set[str] = set()
        if not self.started_connections and self.object_count < 4:
            options.add(ADD)
        if (
            self.object_count >= 1
            and self.connection_count < 6
            and self._has_available_connection()
        ):
            options.add(CONNECT)
        if self.object_count >= 1:
            options.add(EOS)
        return options

    def _has_available_connection(self) -> bool:
        for source in range(self.object_count):
            for target in range(source + 1, self.object_count):
                if (source, target) not in self.used_pairs:
                    return True
        return False

    def _pair_key(self, target_index: int) -> tuple[int, int]:
        if self.source_index is None:
            raise ValueError("source index is unavailable")
        return (
            min(self.source_index, target_index),
            max(self.source_index, target_index),
        )

    def advance(self, token: str) -> None:
        if not self.accepts(token):
            raise ValueError(f"token {token!r} is invalid in grammar state")
        if self.operation is None:
            if token == ADD:
                self.operation = ADD
                self.field_index = 1
            elif token == CONNECT:
                self.started_connections = True
                self.operation = CONNECT
                self.field_index = 1
                self.source_index = None
            else:
                self.complete = True
            return

        if self.operation == ADD:
            self.field_index += 1
            if self.field_index > 5:
                self.operation = None
                self.field_index = 0
                self.object_count += 1
            return

        if self.operation == CONNECT:
            if self.field_index == 1:
                self.source_index = int(token)
            elif self.field_index == 2:
                target_index = int(token)
                self.used_pairs.add(self._pair_key(target_index))
            self.field_index += 1
            if self.field_index > 4:
                self.operation = None
                self.field_index = 0
                self.source_index = None
                self.connection_count += 1
            return

        raise AssertionError("unreachable grammar state")


def _apply_grammar_mask(
    logits: torch.Tensor,
    vocabulary: Vocabulary,
    generated: list[str],
    required_object_sizes: tuple[int, ...] | None = None,
) -> torch.Tensor:
    state = GrammarState.from_tokens(generated)
    allowed_tokens = state.valid_tokens(required_object_sizes)
    if not allowed_tokens:
        raise RuntimeError("grammar produced no valid continuation")
    mask = torch.full_like(logits, -torch.inf)
    for token in allowed_tokens:
        token_id = vocabulary.token_to_id.get(token)
        if token_id is not None:
            mask[token_id] = logits[token_id]
    return mask


def _sample_token(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_p: float,
) -> int:
    if temperature <= 0:
        return int(torch.argmax(logits).item())
    scores = logits / temperature
    probabilities = torch.softmax(scores, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probabilities, sorted_indices = torch.sort(
            probabilities,
            descending=True,
        )
        cumulative = torch.cumsum(sorted_probabilities, dim=0)
        remove = cumulative > top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        sorted_probabilities = sorted_probabilities.masked_fill(
            remove,
            0.0,
        )
        probabilities = torch.zeros_like(probabilities)
        probabilities[sorted_indices] = sorted_probabilities
        probabilities = probabilities / probabilities.sum()
    return int(torch.multinomial(probabilities, 1).item())


@torch.inference_mode()
def generate_program(
    model: DecoderTransformer,
    vocabulary: Vocabulary,
    instruction: str,
    *,
    device: torch.device | str = "cpu",
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    top_p: float = 0.9,
    required_object_sizes: tuple[int, ...] | None = None,
) -> GenerationResult:
    model.eval()
    device = torch.device(device)
    prompt = (
        [vocabulary.bos_id] + vocabulary.encode_text(instruction) + [vocabulary.sep_id]
    )
    input_ids = torch.tensor([prompt], dtype=torch.long, device=device)
    generated: list[str] = []
    for _ in range(max_new_tokens):
        if input_ids.shape[1] >= model.config.max_seq_len:
            break
        logits = model(input_ids)[0, -1]
        masked = _apply_grammar_mask(
            logits,
            vocabulary,
            generated,
            required_object_sizes,
        )
        next_id = _sample_token(
            masked,
            temperature=temperature,
            top_p=top_p,
        )
        token = vocabulary.id_to_token[next_id]
        generated.append(token)
        if token == EOS:
            break
        next_tensor = torch.tensor(
            [[next_id]],
            dtype=torch.long,
            device=device,
        )
        input_ids = torch.cat([input_ids, next_tensor], dim=1)
    full_tokens = [BOS] + generated
    parsed = parse_tokens(full_tokens)
    return GenerationResult(
        tokens=tuple(full_tokens),
        program=parsed.program,
        valid=parsed.valid,
        errors=parsed.errors,
    )


def load_generator_checkpoint(
    path: str | Path,
    *,
    device: torch.device | str = "cpu",
) -> tuple[DecoderTransformer, Vocabulary, dict[str, Any]]:
    checkpoint = torch.load(
        Path(path),
        map_location=device,
        weights_only=True,
    )
    vocabulary = Vocabulary.from_dict(checkpoint["vocabulary"])
    config = TransformerConfig.from_dict(checkpoint["model_config"])
    model = DecoderTransformer(config)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return model, vocabulary, checkpoint

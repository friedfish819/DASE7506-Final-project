"""Deterministic word-level tokenizer for the controlled scene language."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

from canvasagent.dsl.constants import (
    ADD,
    BOS,
    CONNECT,
    CONNECTION_COLORS,
    CONNECTION_STYLES,
    EOS,
    INVALID,
    OBJECT_COLORS,
    PAD,
    SHAPES,
    SPECIAL_TOKENS,
    UNK,
)

SEP = "<SEP>"
TOKEN_PATTERN = re.compile(r"[a-z]+|\d+|[():,.]")


def normalize_text(text: str) -> str:
    return " ".join(text.lower().strip().split())


def tokenize_text(text: str) -> tuple[str, ...]:
    return tuple(TOKEN_PATTERN.findall(normalize_text(text)))


def fixed_vocabulary_tokens() -> tuple[str, ...]:
    tokens = set(SPECIAL_TOKENS) | {SEP}
    tokens.update({ADD, CONNECT})
    tokens.update(SHAPES)
    tokens.update(OBJECT_COLORS)
    tokens.update(CONNECTION_COLORS)
    tokens.update(CONNECTION_STYLES)
    tokens.update(str(value) for value in range(10))
    return tuple(sorted(tokens))


class Vocabulary:
    def __init__(self, tokens: Iterable[str]):
        unique = sorted(set(tokens))
        required = set(SPECIAL_TOKENS) | {SEP}
        missing = sorted(required - set(unique))
        if missing:
            raise ValueError(f"vocabulary is missing special tokens: {missing}")
        self.tokens = tuple(unique)
        self.token_to_id = {token: index for index, token in enumerate(self.tokens)}
        self.id_to_token = {index: token for token, index in self.token_to_id.items()}
        self.pad_id = self.token_to_id[PAD]
        self.bos_id = self.token_to_id[BOS]
        self.eos_id = self.token_to_id[EOS]
        self.sep_id = self.token_to_id[SEP]
        self.unk_id = self.token_to_id[UNK]
        self.invalid_id = self.token_to_id[INVALID]

    def __len__(self) -> int:
        return len(self.tokens)

    @classmethod
    def build(cls, texts: Iterable[str]) -> "Vocabulary":
        tokens = set(fixed_vocabulary_tokens())
        for text in texts:
            tokens.update(tokenize_text(text))
        return cls(tokens)

    def encode_text(self, text: str) -> list[int]:
        return [
            self.token_to_id.get(token, self.unk_id) for token in tokenize_text(text)
        ]

    def encode_tokens(self, tokens: Iterable[str]) -> list[int]:
        return [self.token_to_id.get(token, self.unk_id) for token in tokens]

    def decode(self, ids: Iterable[int]) -> list[str]:
        return [self.id_to_token.get(index, UNK) for index in ids]

    def contains(self, token: str) -> bool:
        return token in self.token_to_id

    def to_dict(self) -> dict:
        return {
            "tokens": list(self.tokens),
            "special": {
                "pad": PAD,
                "bos": BOS,
                "eos": EOS,
                "sep": SEP,
                "unk": UNK,
                "invalid": INVALID,
            },
        }

    @classmethod
    def from_dict(cls, value: dict) -> "Vocabulary":
        return cls(value["tokens"])

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "Vocabulary":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

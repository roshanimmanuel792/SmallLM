"""YAML-backed configs for tokenizer, model, data, and training."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


def _require(d: dict, key: str) -> Any:
    if key not in d:
        raise KeyError(f"Missing required config key: {key}")
    return d[key]


@dataclass
class ModelConfig:
    n_layers: int
    dim: int
    n_heads: int
    n_kv_heads: int
    hidden_dim: int
    vocab_size: int
    max_seq_len: int
    rope_theta: float = 10000.0
    dropout: float = 0.0
    norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.dim % self.n_heads != 0:
            raise ValueError("dim must be divisible by n_heads")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    @property
    def n_rep(self) -> int:
        """How many times each KV head is repeated for GQA."""
        return self.n_heads // self.n_kv_heads


@dataclass
class TokenizerConfig:
    vocab_size: int
    path: str = "data/tinystories/tokenizer.json"
    train_chars: int = 3_000_000


@dataclass
class DataConfig:
    dataset: str = "tinystories"
    data_dir: str = "data/tinystories"
    train_bytes: int | None = 40_000_000
    seq_len: int = 256


@dataclass
class TrainConfig:
    batch_size: int = 8
    grad_accum: int = 4
    max_steps: int = 2500
    lr: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 100
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    eval_every: int = 250
    eval_batches: int = 20
    save_dir: str = "checkpoints/toy"
    seed: int = 42
    log_every: int = 25
    num_workers: int = 0


@dataclass
class AxiomConfig:
    name: str
    model: ModelConfig
    tokenizer: TokenizerConfig
    data: DataConfig
    train: TrainConfig = field(default_factory=TrainConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> AxiomConfig:
        path = Path(path)
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> AxiomConfig:
        return cls(
            name=raw.get("name", "axiom"),
            model=ModelConfig(**_require(raw, "model")),
            tokenizer=TokenizerConfig(**_require(raw, "tokenizer")),
            data=DataConfig(**_require(raw, "data")),
            train=TrainConfig(**raw.get("train", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "model": self.model.__dict__,
            "tokenizer": self.tokenizer.__dict__,
            "data": self.data.__dict__,
            "train": self.train.__dict__,
        }

"""Model configuration and small config helpers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any


@dataclass
class ModelConfig:
    """Hyper-parameters of the decoder-only Transformer.

    The defaults in ``configs/milltron-50m-v1-test.json`` give 49,994,240 trainable
    parameters (vocabulary embeddings are tied with the language-model head).
    """

    vocab_size: int = 4096
    d_model: int = 512
    n_layers: int = 14
    n_heads: int = 8
    ffn_hidden: int = 1544
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    dropout: float = 0.0
    norm_eps: float = 1e-5
    initializer_range: float = 0.02

    def __post_init__(self) -> None:
        if self.vocab_size <= 0 or self.d_model <= 0 or self.n_layers <= 0:
            raise ValueError("vocab_size, d_model and n_layers must be positive")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("head dimension must be even for RoPE")
        if self.ffn_hidden <= 0 or self.max_seq_len <= 0:
            raise ValueError("ffn_hidden and max_seq_len must be positive")

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "ModelConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in values.items() if k in known})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def parameter_count(self) -> int:
        """Analytic parameter count for the dense, tied-embedding architecture."""

        head_dim = self.d_model // self.n_heads
        attention = 4 * self.d_model * self.d_model
        mlp = 3 * self.d_model * self.ffn_hidden
        norms = 2 * self.d_model  # input norm + post-attention norm per block
        per_layer = attention + mlp + norms
        # Token embeddings (also used as the output projection) + final norm.
        return self.vocab_size * self.d_model + self.n_layers * per_layer + self.d_model


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["model"] = ModelConfig.from_dict(cfg.get("model", {})).to_dict()
    cfg.setdefault("training", {})
    cfg.setdefault("name", Path(path).stem)
    return cfg


def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

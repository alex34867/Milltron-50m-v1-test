"""Self-contained checkpoints: weights, model config and tokenizer in one file."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .config import ModelConfig
from .model import MilltronForCausalLM
from .tokenizer import MilltronTokenizer

FORMAT = "milltron-checkpoint-v1"
LEGACY_FORMATS = {"lumi-checkpoint-v1"}


def save_checkpoint(
    path: str | Path,
    model: MilltronForCausalLM,
    tokenizer: MilltronTokenizer,
    metadata: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {}
    for key, value in model.state_dict().items():
        tensor = value.detach().cpu()
        if tensor.is_floating_point():
            tensor = tensor.to(torch.float16)
        state[key] = tensor
    payload = {
        "format": FORMAT,
        "model_config": model.config.to_dict(),
        "model_state": state,
        "tokenizer": tokenizer.to_str(),
        "metadata": metadata or {},
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_checkpoint(
    path: str | Path, device: str | torch.device = "cpu"
) -> tuple[MilltronForCausalLM, MilltronTokenizer, dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") not in ({FORMAT} | LEGACY_FORMATS):
        raise ValueError(f"unsupported checkpoint format: {payload.get('format')!r}")
    config = ModelConfig.from_dict(payload["model_config"])
    tokenizer = MilltronTokenizer.from_str(payload["tokenizer"])
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("tokenizer / model vocabulary size mismatch")
    model = MilltronForCausalLM(config)
    model.load_state_dict(payload["model_state"])
    model.to(device)
    model.eval()
    return model, tokenizer, payload.get("metadata", {})


def load_model_only(
    path: str | Path, device: str | torch.device = "cpu"
) -> tuple[MilltronForCausalLM, MilltronTokenizer]:
    model, tokenizer, _ = load_checkpoint(path, device=device)
    return model, tokenizer

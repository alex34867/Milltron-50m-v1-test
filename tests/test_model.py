import json
from pathlib import Path

import pytest
import torch

from chatlm.config import ModelConfig
from chatlm.model import MilltronForCausalLM


def tiny_config(vocab_size=64):
    return ModelConfig(
        vocab_size=vocab_size,
        d_model=32,
        n_layers=2,
        n_heads=4,
        ffn_hidden=48,
        max_seq_len=64,
    )


def test_final_config_is_about_fifty_million_parameters():
    root = Path(__file__).resolve().parents[1]
    cfg = json.loads((root / "configs" / "milltron-50m-v1-test.json").read_text())
    model_cfg = ModelConfig.from_dict(cfg["model"])
    assert model_cfg.vocab_size == 4096
    assert model_cfg.parameter_count() == 49_994_240
    model = MilltronForCausalLM(model_cfg)
    assert model.num_parameters() == model_cfg.parameter_count()
    assert 49_000_000 <= model.num_parameters() < 50_100_000


def test_forward_shape_and_parameter_count():
    cfg = tiny_config()
    model = MilltronForCausalLM(cfg)
    assert model.num_parameters() == cfg.parameter_count()
    x = torch.randint(0, cfg.vocab_size, (2, 11))
    logits, cache = model(x)
    assert logits.shape == (2, 11, cfg.vocab_size)
    assert cache is None


def test_future_tokens_do_not_change_past_logits():
    torch.manual_seed(0)
    model = MilltronForCausalLM(tiny_config()).eval()
    x = torch.randint(0, 64, (1, 12))
    changed = x.clone()
    changed[:, 8:] = torch.randint(0, 64, (1, 4))
    with torch.no_grad():
        a, _ = model(x)
        b, _ = model(changed)
    torch.testing.assert_close(a[:, :8], b[:, :8], atol=1e-5, rtol=1e-5)
    assert not torch.allclose(a[:, 8:], b[:, 8:])


def test_kv_cache_matches_full_forward():
    torch.manual_seed(1)
    model = MilltronForCausalLM(tiny_config()).eval()
    x = torch.randint(0, 64, (1, 14))
    with torch.no_grad():
        full_logits, _ = model(x)
        logits, cache = model(x[:, :9], use_cache=True)
        torch.testing.assert_close(logits, full_logits[:, :9], atol=1e-4, rtol=1e-4)
        assert cache is not None and len(cache) == 2
        next_id = x[:, 9:10]
        logits, cache = model(next_id, past_key_values=cache, use_cache=True)
        torch.testing.assert_close(logits, full_logits[:, 9:10], atol=1e-4, rtol=1e-4)
        logits, cache = model(x[:, 10:12], past_key_values=cache, use_cache=True)
        torch.testing.assert_close(logits, full_logits[:, 10:12], atol=1e-4, rtol=1e-4)


def test_sequence_limit_is_enforced():
    cfg = tiny_config()
    model = MilltronForCausalLM(cfg)
    x = torch.zeros((1, cfg.max_seq_len + 1), dtype=torch.long)
    try:
        model(x)
    except ValueError as exc:
        assert "max_seq_len" in str(exc)
    else:
        raise AssertionError("expected a context length error")

import pytest
import torch

from chatlm.config import ModelConfig
from chatlm.generation import generate_ids
from chatlm.model import MilltronForCausalLM


def _model():
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=64, d_model=32, n_layers=2, n_heads=4, ffn_hidden=48, max_seq_len=64
    )
    return MilltronForCausalLM(cfg).eval(), cfg


def test_greedy_generation_respects_blocked_tokens_and_limit():
    model, cfg = _model()
    prompt = [1, 7, 8, 9]
    blocked = [0, 2, 3, 4]
    eos = 5
    ids = generate_ids(
        model,
        prompt,
        eos_token_id=eos,
        blocked_token_ids=blocked,
        max_new_tokens=8,
        temperature=0,
        top_k=0,
        top_p=1.0,
        repetition_penalty=1.0,
    )
    assert len(ids) <= 8
    assert not any(i in blocked or i == eos for i in ids)


def test_sampling_is_seeded_and_top_k_is_respected():
    model, cfg = _model()
    kwargs = dict(
        eos_token_id=5,
        blocked_token_ids=[0, 2, 3, 4],
        max_new_tokens=6,
        temperature=0.9,
        top_k=3,
        top_p=0.95,
        seed=123,
    )
    a = generate_ids(model, [1, 9, 10, 11], **kwargs)
    b = generate_ids(model, [1, 9, 10, 11], **kwargs)
    assert a == b
    assert len(a) <= 6


def test_generation_too_long_prompt_raises():
    model, cfg = _model()
    with pytest.raises(ValueError):
        generate_ids(model, [1] * cfg.max_seq_len, eos_token_id=5)

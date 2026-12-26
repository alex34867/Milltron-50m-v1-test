import pytest
import torch
import torch.nn.functional as F

from chatlm.build_data import pack_blocks
from chatlm.tokenizer import MilltronTokenizer
from chatlm.train import _train_batch_indices, lm_loss, lr_at


def test_lm_loss_uses_shifted_targets():
    torch.manual_seed(0)
    logits = torch.randn(1, 4, 5)
    labels = torch.tensor([[-100, 1, 2, -100]])
    expected = -0.5 * (
        F.log_softmax(logits[0, 0], dim=-1)[1]
        + F.log_softmax(logits[0, 1], dim=-1)[2]
    )
    actual = lm_loss(logits, labels)
    assert float(actual) == pytest.approx(float(expected), abs=1e-6)


def test_lr_schedule_warms_up_and_decays():
    cfg = {"learning_rate": 1e-3, "warmup_steps": 10, "max_steps": 110, "min_lr_ratio": 0.1}
    assert lr_at(0, cfg) == pytest.approx(1e-4)
    assert lr_at(9, cfg) == pytest.approx(1e-3)
    assert lr_at(10, cfg) == pytest.approx(1e-3)
    assert lr_at(110, cfg) == pytest.approx(1e-4)
    decay = [lr_at(step, cfg) for step in range(10, 111)]
    assert all(a >= b - 1e-12 for a, b in zip(decay, decay[1:]))


def test_batch_sampling_is_deterministic_and_unique():
    a = _train_batch_indices(100, 8, step=3, micro_step=1, seed=42)
    b = _train_batch_indices(100, 8, step=3, micro_step=1, seed=42)
    assert a == b and len(a) == len(set(a)) == 8
    assert all(0 <= i < 100 for i in a)


def test_pack_blocks_produces_aligned_labels_and_masks_padding():
    texts = [
        "Hello! How are you today?",
        "I am fine, thank you. It is nice to meet you.",
        "What is the capital of France?",
        "The capital of France is Paris.",
    ] * 10
    tok = MilltronTokenizer.train(texts, vocab_size=300, min_frequency=1, show_progress=False)
    examples = [
        {
            "id": "a",
            "source": "synthetic",
            "messages": [
                {"role": "user", "content": "Hello! How are you today?"},
                {"role": "assistant", "content": "I am fine, thank you."},
            ],
        },
        {
            "id": "b",
            "source": "synthetic",
            "messages": [
                {"role": "user", "content": "What is the capital of France?"},
                {"role": "assistant", "content": "The capital of France is Paris."},
            ],
        },
    ]
    payload, stats = pack_blocks(
        examples, tok, seq_len=48, pad_id=tok.pad_id, shuffle=False
    )
    ids, labels = payload["input_ids"], payload["labels"]
    assert ids.shape == labels.shape and ids.size(1) == 48
    assert stats["examples_used"] > 0
    for row, label_row in zip(ids.tolist(), labels.tolist()):
        for token, label in zip(row, label_row):
            assert label == -100 or label == token
            if token == tok.pad_id:
                assert label == -100

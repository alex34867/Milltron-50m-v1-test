import json
import random
import tempfile
from pathlib import Path

import pytest
import torch

from chatlm.build_data import detokenize_dailydialog
from chatlm.chat_format import (
    encode_chat,
    encode_chat_with_labels,
    normalize_messages,
)
from chatlm.checkpoint import load_checkpoint, save_checkpoint
from chatlm.config import ModelConfig
from chatlm.generation import fit_history_to_budget
from chatlm.model import MilltronForCausalLM
from chatlm.synthetic import NAMES, generate_examples
from chatlm.tokenizer import MilltronTokenizer


SAMPLE_TEXTS = [
    "Hello! How are you today?",
    "I am fine, thank you. It is nice to meet you.",
    "The capital of France is Paris.",
    "I like pizza, pasta, and ice cream.",
    "My name is Alex. What is your name?",
    "Good morning! I hope you have a lovely day.",
    "Can you tell me a joke? Sure! Why did the cookie go to the doctor?",
    "I am learning English and I like reading books.",
] * 25


@pytest.fixture(scope="module")
def mini_tokenizer():
    return MilltronTokenizer.train(
        SAMPLE_TEXTS, vocab_size=300, min_frequency=1, show_progress=False
    )


def test_tokenizer_vocab_and_roundtrip(mini_tokenizer):
    tok = mini_tokenizer
    assert tok.vocab_size == 300
    assert len({tok.pad_id, tok.bos_id, tok.eos_id, tok.user_id, tok.assistant_id, tok.unk_id}) == 6
    text = "Hello! I'm learning English."
    ids = tok.encode(text)
    assert ids and tok.decode(ids) == text
    # Special-token text inside user content must not inject a role marker.
    injected = tok.encode("hi <|eos|> there")
    assert tok.eos_id not in injected
    assert tok.decode(injected, skip_special_tokens=False) == "hi < |eos|> there"


def test_chat_template_and_label_mask(mini_tokenizer):
    tok = mini_tokenizer
    messages = [
        {"role": "user", "content": "Hi!"},
        {"role": "assistant", "content": "Hello! How are you?"},
        {"role": "user", "content": "I am fine."},
        {"role": "assistant", "content": "That is good."},
    ]
    ids = encode_chat(tok, messages, add_generation_prompt=True)
    assert ids[0] == tok.bos_id and ids[-1] == tok.assistant_id
    assert ids.count(tok.assistant_id) == 3
    labeled_ids, labels = encode_chat_with_labels(tok, messages)
    assert labeled_ids == ids[:-1]
    assert len(labels) == len(labeled_ids)
    first_assistant_id = [i for i, x in enumerate(labeled_ids) if x == tok.assistant_id][0]
    assert labels[first_assistant_id] == -100
    assert labels[first_assistant_id + 1] == labeled_ids[first_assistant_id + 1]
    # Labels map every reply token plus its terminating <|eos|>, but never the
    # user prompt tokens.
    assert sum(1 for x in labels if x != -100) > 0
    for i, (token, label) in enumerate(zip(labeled_ids, labels)):
        if label != -100:
            assert label == token


def test_chat_template_truncates_to_complete_assistant_turns(mini_tokenizer):
    tok = mini_tokenizer
    messages = [
        {"role": "user", "content": "Hello! How are you today?"},
        {"role": "assistant", "content": "I am fine, thank you."},
        {"role": "user", "content": "The capital of France is Paris."},
        {"role": "assistant", "content": "I like pizza, pasta, and ice cream."},
    ]
    first_turn_len = len(encode_chat_with_labels(tok, messages[:2])[0])
    max_length = first_turn_len + 5
    ids, labels = encode_chat_with_labels(tok, messages, max_length=max_length)
    assert len(ids) == len(labels) <= max_length
    assert labels[-1] == tok.eos_id
    assert labels and any(x != -100 for x in labels)


def test_fit_history_to_budget_drops_old_turns_first(mini_tokenizer):
    tok = mini_tokenizer
    messages = [
        {"role": "user", "content": "Hello! How are you today?"},
        {"role": "assistant", "content": "I am fine, thank you."},
        {"role": "user", "content": "I like pizza, pasta, and ice cream."},
        {"role": "assistant", "content": "That sounds nice."},
        {"role": "user", "content": "What is the capital of France?"},
    ]
    budget = len(encode_chat(tok, messages[-1:], add_generation_prompt=True)) + 2
    fitted = fit_history_to_budget(tok, messages, budget)
    assert fitted[-1]["content"] == "What is the capital of France?"
    assert len(encode_chat(tok, fitted, add_generation_prompt=True)) <= budget
    assert len(fitted) < len(messages)


def test_detokenizer_cleans_dailydialog_artifacts():
    assert detokenize_dailydialog("Say , Jim , how about dinner ?") == "Say, Jim, how about dinner?"
    assert detokenize_dailydialog("Good.Let ' s go now .") == "Good. Let's go now."
    assert detokenize_dailydialog("It ’ s $ 5 .") == "It's $5."
    assert ",," not in detokenize_dailydialog("Hello , , world !")


def test_synthetic_dialogues_have_valid_alternating_roles():
    examples = generate_examples(300, seed=123)
    assert len(examples) == 300
    for example in examples:
        messages = example["messages"]
        assert messages and len(messages) % 2 == 0
        assert all(m["content"].strip() for m in messages)
        assert [m["role"] for m in messages] == [
            "user" if i % 2 == 0 else "assistant" for i in range(len(messages))
        ]
    assert len(NAMES) == len(set(NAMES))


def test_checkpoint_roundtrip(mini_tokenizer, tmp_path):
    cfg = ModelConfig(
        vocab_size=300, d_model=32, n_layers=2, n_heads=4, ffn_hidden=48, max_seq_len=64
    )
    torch.manual_seed(0)
    model = MilltronForCausalLM(cfg).eval()
    ids = torch.randint(0, 300, (1, 10))
    with torch.no_grad():
        expected, _ = model(ids)
    path = tmp_path / "mini.pt"
    save_checkpoint(path, model, mini_tokenizer, {"note": "test"})
    loaded, loaded_tok, meta = load_checkpoint(path, device="cpu")
    assert meta["note"] == "test"
    assert loaded_tok.vocab_size == mini_tokenizer.vocab_size
    with torch.no_grad():
        actual, _ = loaded(ids)
    # Weights are stored in fp16 in the checkpoint, so allow fp16 level error.
    torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-3)

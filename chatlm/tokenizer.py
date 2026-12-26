"""Byte-level BPE tokenizer for Milltron 50m-v1-test.

The vocabulary is small on purpose (4096 tokens) to leave most of the 50M
parameter budget for the Transformer itself.  ``tokenizers`` is only used for
the tokenizer; the model and training loop are pure PyTorch.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|user|>",
    "<|assistant|>",
    "<|unk|>",
]


class MilltronTokenizer:
    def __init__(self, backend: Tokenizer) -> None:
        self.backend = backend
        self.pad_token = "<|pad|>"
        self.bos_token = "<|bos|>"
        self.eos_token = "<|eos|>"
        self.user_token = "<|user|>"
        self.assistant_token = "<|assistant|>"
        self.unk_token = "<|unk|>"
        self.pad_id = backend.token_to_id(self.pad_token)
        self.bos_id = backend.token_to_id(self.bos_token)
        self.eos_id = backend.token_to_id(self.eos_token)
        self.user_id = backend.token_to_id(self.user_token)
        self.assistant_id = backend.token_to_id(self.assistant_token)
        self.unk_id = backend.token_to_id(self.unk_token)
        missing = [
            tok
            for tok, idx in {
                self.pad_token: self.pad_id,
                self.bos_token: self.bos_id,
                self.eos_token: self.eos_id,
                self.user_token: self.user_id,
                self.assistant_token: self.assistant_id,
                self.unk_token: self.unk_id,
            }.items()
            if idx is None
        ]
        if missing:
            raise ValueError(f"tokenizer is missing special tokens: {missing}")
        self.special_ids = {
            self.pad_id,
            self.bos_id,
            self.eos_id,
            self.user_id,
            self.assistant_id,
            self.unk_id,
        }
        # These tokens should never be emitted in a normal assistant reply.
        self.stop_ids = [self.eos_id, self.bos_id, self.user_id, self.assistant_id]

    @property
    def vocab_size(self) -> int:
        return self.backend.get_vocab_size()

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int = 4096,
        min_frequency: int = 2,
        show_progress: bool = True,
    ) -> "MilltronTokenizer":
        backend = Tokenizer(models.BPE(unk_token="<|unk|>"))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=show_progress,
        )
        backend.train_from_iterator(texts, trainer=trainer)
        actual = backend.get_vocab_size()
        if actual != vocab_size:
            raise ValueError(
                f"BPE produced {actual} tokens, expected {vocab_size}. "
                "Use a larger corpus or a smaller min_frequency."
            )
        return cls(backend)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        # Escape special-token literals inside user text so they can never inject
        # role or end-of-sequence tokens into a chat prompt.
        safe = text
        for token in SPECIAL_TOKENS:
            safe = safe.replace(token, token.replace("<|", "< |"))
        return self.backend.encode(safe, add_special_tokens=add_special_tokens).ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return self.backend.decode(
            [int(i) for i in ids], skip_special_tokens=skip_special_tokens
        )

    def token_to_id(self, token: str) -> int | None:
        return self.backend.token_to_id(token)

    def id_to_token(self, idx: int) -> str | None:
        return self.backend.id_to_token(idx)

    def get_vocab(self) -> dict[str, int]:
        return self.backend.get_vocab()

    def to_str(self) -> str:
        return self.backend.to_str()

    @classmethod
    def from_str(cls, value: str) -> "MilltronTokenizer":
        return cls(Tokenizer.from_str(value))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_str(), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "MilltronTokenizer":
        return cls(Tokenizer.from_file(str(path)))

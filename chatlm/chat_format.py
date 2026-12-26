"""Chat template helpers shared by training, evaluation and inference."""

from __future__ import annotations

from typing import Any, Iterable, Sequence

from .tokenizer import MilltronTokenizer

Message = dict[str, str]


def normalize_messages(messages: Iterable[Any]) -> list[Message]:
    """Accept dict messages or (role, content) pairs and validate them."""

    result: list[Message] = []
    for item in messages:
        if isinstance(item, dict):
            role = item.get("role")
            content = item.get("content")
        else:
            role, content = item
        if role not in {"user", "assistant"}:
            raise ValueError(f"unsupported role: {role!r}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("message content must be a non-empty string")
        result.append({"role": role, "content": content.strip()})
    return result


def encode_chat(
    tokenizer: MilltronTokenizer,
    messages: Sequence[Message],
    add_generation_prompt: bool = False,
) -> list[int]:
    """Encode a conversation in Milltron 50m-v1-test's role-token chat format.

    Format: <|bos|><|user|>...<|eos|><|assistant|>...<|eos|>...
    """

    ids = [tokenizer.bos_id]
    for message in normalize_messages(messages):
        ids.append(
            tokenizer.user_id if message["role"] == "user" else tokenizer.assistant_id
        )
        ids.extend(tokenizer.encode(message["content"]))
        ids.append(tokenizer.eos_id)
    if add_generation_prompt:
        ids.append(tokenizer.assistant_id)
    return ids


def encode_chat_with_labels(
    tokenizer: MilltronTokenizer,
    messages: Sequence[Message],
    max_length: int | None = None,
) -> tuple[list[int], list[int]]:
    """Encode a conversation and build next-token labels for SFT.

    Labels use ``-100`` for prompt tokens, user tokens and role tags.  Only
    assistant content and its terminating <|eos|> contribute to the loss.
    The returned label array is aligned with ``input_ids``; callers must shift
    (``logits[:, :-1]`` against ``labels[:, 1:]``).
    """

    normalized = normalize_messages(messages)
    ids = [tokenizer.bos_id]
    labels = [-100]
    for message in normalized:
        role_id = tokenizer.user_id if message["role"] == "user" else tokenizer.assistant_id
        ids.append(role_id)
        labels.append(-100)
        content_ids = tokenizer.encode(message["content"])
        ids.extend(content_ids)
        if message["role"] == "assistant":
            labels.extend(content_ids)
        else:
            labels.extend([-100] * len(content_ids))
        ids.append(tokenizer.eos_id)
        labels.append(tokenizer.eos_id if message["role"] == "assistant" else -100)

    if max_length is not None and len(ids) > max_length:
        ids = ids[:max_length]
        labels = labels[:max_length]
        # Do not end a training sample in the middle of an assistant response.
        if labels[-1] != tokenizer.eos_id:
            # Trim back to the last completed assistant turn when possible.
            last_eos = next(
                (i for i in range(len(labels) - 1, -1, -1) if labels[i] == tokenizer.eos_id),
                None,
            )
            if last_eos is None:
                return [], []
            ids = ids[: last_eos + 1]
            labels = labels[: last_eos + 1]
    return ids, labels


def decode_assistant_tokens(tokenizer: MilltronTokenizer, ids: Sequence[int]) -> str:
    clean = [
        int(i) for i in ids if int(i) not in tokenizer.special_ids
    ]
    return tokenizer.decode(clean, skip_special_tokens=True).strip()

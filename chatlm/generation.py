"""Token sampling and KV-cache based generation."""

from __future__ import annotations

from typing import Sequence

import torch

from .chat_format import Message, encode_chat, normalize_messages
from .model import MilltronForCausalLM
from .tokenizer import MilltronTokenizer


@torch.inference_mode()
def generate_ids(
    model: MilltronForCausalLM,
    prompt_ids: Sequence[int],
    *,
    eos_token_id: int,
    blocked_token_ids: Sequence[int] = (),
    max_new_tokens: int = 96,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
    seed: int | None = None,
) -> list[int]:
    """Generate assistant tokens after a prompt using a KV cache."""

    if not prompt_ids:
        raise ValueError("prompt_ids must not be empty")
    if len(prompt_ids) >= model.config.max_seq_len:
        raise ValueError("prompt is too long for the model context window")
    device = next(model.parameters()).device
    max_new = min(max_new_tokens, model.config.max_seq_len - len(prompt_ids))
    input_ids = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
    logits, past = model(input_ids, use_cache=True)
    generated: list[int] = []
    history = set(int(i) for i in prompt_ids)
    blocked = [int(i) for i in blocked_token_ids if int(i) != eos_token_id]
    blocked_tensor = (
        torch.tensor(blocked, dtype=torch.long, device=device) if blocked else None
    )
    generator = None
    if seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(int(seed))

    for _ in range(max_new):
        scores = logits[:, -1, :].float().clone()
        if blocked_tensor is not None:
            scores[:, blocked_tensor] = float("-inf")

        if repetition_penalty != 1.0 and history:
            unique = torch.tensor(sorted(history), dtype=torch.long, device=device)
            selected = scores[0, unique]
            scores[0, unique] = torch.where(
                selected < 0, selected * repetition_penalty, selected / repetition_penalty
            )

        if temperature <= 0:
            next_id = int(torch.argmax(scores, dim=-1).item())
        else:
            scores = scores / max(float(temperature), 1e-6)
            if top_k and top_k > 0:
                k = min(int(top_k), scores.size(-1))
                kth = torch.topk(scores, k, dim=-1).values[:, -1:]
                scores = scores.masked_fill(scores < kth, float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            if top_p and 0 < top_p < 1:
                sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                cumulative = torch.cumsum(sorted_probs, dim=-1)
                keep = cumulative - sorted_probs < top_p
                keep[:, 0] = True
                filtered = torch.zeros_like(probs).scatter(
                    -1, sorted_indices, sorted_probs * keep
                )
                if filtered.sum() <= 0:
                    filtered = probs
                probs = filtered / filtered.sum(dim=-1, keepdim=True)
            next_id = int(
                torch.multinomial(probs, num_samples=1, generator=generator).item()
            )

        if next_id == eos_token_id:
            break
        generated.append(next_id)
        history.add(next_id)
        if len(prompt_ids) + len(generated) >= model.config.max_seq_len:
            break
        token = torch.tensor([[next_id]], dtype=torch.long, device=device)
        logits, past = model(token, past_key_values=past, use_cache=True)
    return generated


def fit_history_to_budget(
    tokenizer: MilltronTokenizer,
    messages: Sequence[Message | tuple[str, str]],
    max_prompt_tokens: int,
) -> list[Message]:
    """Drop old turns, then trim the latest message, until the prompt fits."""

    current = normalize_messages(messages)
    if len(encode_chat(tokenizer, current, add_generation_prompt=True)) <= max_prompt_tokens:
        return current

    # Remove whole old turns first so the remaining dialogue stays coherent.
    while len(current) > 1:
        if (
            len(current) >= 2
            and current[0]["role"] == "user"
            and current[1]["role"] == "assistant"
        ):
            current = current[2:]
        else:
            current = current[1:]
        if len(encode_chat(tokenizer, current, add_generation_prompt=True)) <= max_prompt_tokens:
            return current

    # A single very long message: keep the most recent suffix that fits.
    content = current[0]["content"]
    low, high = 1, len(content)
    best = current
    while low <= high:
        mid = (low + high) // 2
        candidate = [{"role": current[0]["role"], "content": content[-mid:]}]
        if len(encode_chat(tokenizer, candidate, add_generation_prompt=True)) <= max_prompt_tokens:
            best = candidate
            low = mid + 1
        else:
            high = mid - 1
    if len(encode_chat(tokenizer, best, add_generation_prompt=True)) > max_prompt_tokens:
        raise ValueError("max_prompt_tokens is too small for the chat template")
    return best


def generate_reply(
    model: MilltronForCausalLM,
    tokenizer: MilltronTokenizer,
    messages: Sequence[Message | tuple[str, str]],
    *,
    max_new_tokens: int = 96,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
    seed: int | None = None,
) -> str:
    """Build a chat prompt, sample a reply, and decode it as text."""

    prompt_budget = max(8, model.config.max_seq_len - max_new_tokens)
    fitted = fit_history_to_budget(tokenizer, messages, prompt_budget)
    prompt_ids = encode_chat(tokenizer, fitted, add_generation_prompt=True)
    blocked = [
        tokenizer.pad_id,
        tokenizer.bos_id,
        tokenizer.user_id,
        tokenizer.assistant_id,
        tokenizer.unk_id,
    ]
    ids = generate_ids(
        model,
        prompt_ids,
        eos_token_id=tokenizer.eos_id,
        blocked_token_ids=blocked,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        seed=seed,
    )
    return tokenizer.decode(ids, skip_special_tokens=True).strip()

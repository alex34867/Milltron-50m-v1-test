"""A small LLaMA-style causal language model implemented in plain PyTorch."""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig

KVCache = list[tuple[torch.Tensor, torch.Tensor]]


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_dtype = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * self.weight.float()).to(original_dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply rotary position embeddings.

    x: [batch, heads, time, head_dim]
    cos/sin: [time, head_dim // 2]
    """

    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    # Duplicate frequencies so the first half of each head rotates with the
    # second half, as in the original LLaMA implementation.
    cos = torch.cat((cos, cos), dim=-1)
    sin = torch.cat((sin, sin), dim=-1)
    return x * cos + _rotate_half(x) * sin


class Attention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.d_model = config.d_model
        self.dropout = config.dropout

        self.q_proj = nn.Linear(config.d_model, config.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.n_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.n_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.n_heads * self.head_dim, config.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_key_value: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
        batch, seq_len, _ = x.shape
        q = self.q_proj(x).view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        past_len = 0
        if past_key_value is not None:
            past_k, past_v = past_key_value
            past_len = past_k.size(2)
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)

        if past_len == 0:
            # The standard training/prefill case: square causal attention.
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=seq_len > 1,
            )
        elif seq_len == 1:
            # Decoding: one query can attend to the whole cache.
            out = F.scaled_dot_product_attention(
                q, k, v, dropout_p=0.0, is_causal=False
            )
        else:
            # Chunked decoding with an existing cache.
            key_positions = torch.arange(k.size(2), device=x.device)
            query_positions = key_positions[-seq_len:].view(seq_len, 1)
            mask = key_positions.view(1, -1) <= query_positions
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False
            )

        out = out.transpose(1, 2).contiguous().view(batch, seq_len, self.d_model)
        out = self.o_proj(out)
        present = (k, v) if use_cache else None
        return out, present


class MLP(nn.Module):
    """SwiGLU feed-forward network."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.d_model, config.ffn_hidden, bias=False)
        self.up_proj = nn.Linear(config.d_model, config.ffn_hidden, bias=False)
        self.down_proj = nn.Linear(config.ffn_hidden, config.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.input_norm = RMSNorm(config.d_model, config.norm_eps)
        self.attn = Attention(config)
        self.post_attention_norm = RMSNorm(config.d_model, config.norm_eps)
        self.mlp = MLP(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_key_value: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
        attn_out, present = self.attn(
            self.input_norm(x), cos, sin, past_key_value, use_cache
        )
        x = x + attn_out
        x = x + self.mlp(self.post_attention_norm(x))
        return x, present


class MilltronForCausalLM(nn.Module):
    """Decoder-only Transformer with tied input/output embeddings."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList([Block(config) for _ in range(config.n_layers)])
        self.final_norm = RMSNorm(config.d_model, config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        # Weight tying: one matrix serves as both token embeddings and output head.
        self.lm_head.weight = self.tok_embeddings.weight

        head_dim = config.d_model // config.n_heads
        inv_freq = 1.0 / (
            config.rope_theta
            ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        positions = torch.arange(config.max_seq_len, dtype=torch.float32)
        angles = torch.outer(positions, inv_freq)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

        self.apply(self._init_weights)
        # Scale down residual projections to keep the initial residual stream
        # well behaved as depth grows.
        residual_std = config.initializer_range / math.sqrt(2 * config.n_layers)
        for block in self.layers:
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.mlp.down_proj.weight, mean=0.0, std=residual_std)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def num_parameters(self, only_trainable: bool = True) -> int:
        # ``parameters()`` de-duplicates tied weights automatically.
        return sum(
            p.numel() for p in self.parameters() if not only_trainable or p.requires_grad
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: Optional[KVCache] = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Optional[KVCache]]:
        if input_ids.dim() != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        batch, seq_len = input_ids.shape
        past_len = 0 if past_key_values is None else past_key_values[0][0].size(2)
        if past_len + seq_len > self.config.max_seq_len:
            raise ValueError(
                f"sequence of length {past_len + seq_len} exceeds "
                f"max_seq_len={self.config.max_seq_len}"
            )

        x = self.tok_embeddings(input_ids)
        cos = self.cos[past_len : past_len + seq_len].to(device=x.device, dtype=x.dtype)
        sin = self.sin[past_len : past_len + seq_len].to(device=x.device, dtype=x.dtype)

        presents: Optional[KVCache] = [] if use_cache else None
        for index, block in enumerate(self.layers):
            past = None if past_key_values is None else past_key_values[index]
            x, present = block(x, cos, sin, past_key_value=past, use_cache=use_cache)
            if presents is not None:
                presents.append(present)  # type: ignore[arg-type]

        logits = self.lm_head(self.final_norm(x))
        return logits, presents

    def parameter_summary(self) -> dict[str, int]:
        embedding = self.tok_embeddings.weight.numel()
        total = self.num_parameters()
        return {
            "total": total,
            "embedding_tied": embedding,
            "non_embedding": total - embedding,
        }

    def config_dict(self) -> dict:
        return asdict(self.config)

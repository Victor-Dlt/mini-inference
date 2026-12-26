import torch
from torch import nn

from inference_engine.cache import KVCache
from inference_engine.config import Config
from inference_engine.rope import apply_rope


class Attention(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.hidden_size // self.num_heads

        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.k_proj = nn.Linear(config.hidden_size, self.head_dim * self.num_kv_heads)
        self.v_proj = nn.Linear(config.hidden_size, self.head_dim * self.num_kv_heads)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        angles: torch.Tensor,
        cache: KVCache | None = None,
        layer: int = 0,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        batch, seq_len, _ = x.shape
        q = q.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, angles=angles)
        k = apply_rope(k, angles=angles)

        if cache is not None:
            k, v = cache.update(layer, k, v)

        k = k.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)
        v = v.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)

        scores = q @ k.transpose(-2, -1) / (self.head_dim**0.5)

        total = k.shape[2]
        past = total - seq_len

        mask = torch.ones(seq_len, total, dtype=torch.bool, device=x.device).triu(past+1)

        if pad_mask is not None:
            pad_mask = pad_mask.reshape(batch, 1, 1, total)

            diag = (
                torch.ones(seq_len, total, dtype=torch.bool, device=x.device)
                .triu(past)
                .tril(past)
            )

            mask = mask | (~pad_mask & ~diag)

        scores = scores.masked_fill(mask, float("-inf"))

        weights = torch.softmax(scores, dim=-1)

        attention = weights @ v
        attention = attention.transpose(1, 2)
        attention = attention.reshape(batch, seq_len, self.num_heads * self.head_dim)

        return self.o_proj(attention)

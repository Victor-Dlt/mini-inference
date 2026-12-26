import torch
from torch import nn

from inference_engine.attention import Attention
from inference_engine.cache import KVCache
from inference_engine.config import Config
from inference_engine.layers import MLP, RMSNorm
from inference_engine.rope import compute_angles


class Block(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = Attention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = MLP(config.hidden_size, config.intermediate_size)

    def forward(
        self,
        x: torch.Tensor,
        angles: torch.Tensor,
        cache: KVCache | None = None,
        layer: int = 0,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:

        x = x + self.self_attn(self.input_layernorm(x), angles, cache, layer, pad_mask)
        x = x + self.mlp(self.post_attention_layernorm(x))

        return x


class Model(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([Block(config) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.rope_theta = config.rope_theta

    def forward(
        self,
        token_ids: torch.Tensor,
        cache: KVCache | None = None,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.embed_tokens(token_ids)
        past = cache.length() if cache is not None else 0
        angles = compute_angles(self.head_dim, past + x.shape[1], self.rope_theta).to(x.device)[
            past:
        ]
        for i in range(len(self.layers)):
            x = self.layers[i](x, angles, cache, i, pad_mask)
        x = self.norm(x)

        return x @ self.embed_tokens.weight.T

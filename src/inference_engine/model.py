import torch
from torch import nn

from inference_engine.attention import Attention
from inference_engine.config import Config
from inference_engine.layers import MLP, RMSNorm


class Block(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = Attention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = MLP(config.hidden_size, config.intermediate_size)

    def forward(self, x: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:

        x = x + self.self_attn(self.input_layernorm(x), angles)
        x = x + self.mlp(self.post_attention_layernorm(x))

        return x

import json
from dataclasses import dataclass


@dataclass
class Config:
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    intermediate_size: int
    num_hidden_layers: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float


def load_config(path: str) -> Config:
    with open(path) as file:
        data = json.load(file)
    config = Config(
        hidden_size=data["hidden_size"],
        num_attention_heads=data["num_attention_heads"],
        num_key_value_heads=data["num_key_value_heads"],
        intermediate_size=data["intermediate_size"],
        num_hidden_layers=data["num_hidden_layers"],
        vocab_size=data["vocab_size"],
        rms_norm_eps=data["rms_norm_eps"],
        rope_theta=data["rope_theta"],
    )
    return config


# Qwen2: q, k and v have a bias, o_proj and the MLP do not.


def count_attention_params(config: Config) -> int:
    head_dim = config.hidden_size // config.num_attention_heads
    kv_dim = head_dim * config.num_key_value_heads
    k_proj = config.hidden_size * kv_dim + kv_dim
    q_proj = config.hidden_size**2 + config.hidden_size
    v_proj = kv_dim * config.hidden_size + kv_dim
    o_proj = config.hidden_size**2
    return k_proj + q_proj + v_proj + o_proj


def count_mlp_params(config: Config) -> int:
    gate_proj = config.hidden_size * config.intermediate_size
    up_proj = config.hidden_size * config.intermediate_size
    down_proj = config.hidden_size * config.intermediate_size
    return gate_proj + up_proj + down_proj


def count_params(config: Config) -> int:
    attention_params = count_attention_params(config)
    mlp_params = count_mlp_params(config)
    layer_params = attention_params + mlp_params + 2 * config.hidden_size
    embeddings_params = config.vocab_size * config.hidden_size
    total_params = layer_params * config.num_hidden_layers + embeddings_params + config.hidden_size
    return total_params

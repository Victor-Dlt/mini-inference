"""Grouped-query attention must match the Hugging Face reference and stay causal."""

import torch
from transformers import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention, Qwen2RotaryEmbedding

from inference_engine.attention import Attention
from inference_engine.config import Config
from inference_engine.rope import compute_angles

THETA = 1_000_000.0
CONFIG = Config(
    hidden_size=896,
    num_attention_heads=14,
    num_key_value_heads=2,
    intermediate_size=4864,
    num_hidden_layers=24,
    vocab_size=151936,
    rms_norm_eps=1e-6,
    rope_theta=1_000_000.0,
)


def test_attention_matches_hugging_face():
    torch.manual_seed(0)
    batch, seq_len = 2, 10
    hf_config = Qwen2Config(
        hidden_size=896,
        num_attention_heads=14,
        num_key_value_heads=2,
        rope_parameters={"rope_type": "default", "rope_theta": THETA},
        attn_implementation="eager",
    )
    ours, reference = Attention(CONFIG), Qwen2Attention(hf_config, layer_idx=0)
    ours.load_state_dict(reference.state_dict())
    x = torch.randn(batch, seq_len, 896)
    position_embeddings = Qwen2RotaryEmbedding(hf_config)(x, torch.arange(seq_len)[None])
    causal_mask = torch.full((1, 1, seq_len, seq_len), float("-inf")).triu(1)

    expected, _ = reference(x, position_embeddings, causal_mask)

    actual = ours(x, compute_angles(64, seq_len, THETA))
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_changing_the_future_does_not_change_the_past():
    torch.manual_seed(0)
    attention, angles = Attention(CONFIG), compute_angles(64, 10, THETA)
    x = torch.randn(1, 10, 896)
    changed = x.clone()
    changed[:, 6:] = torch.randn(1, 4, 896)

    before, after = attention(x, angles), attention(changed, angles)

    torch.testing.assert_close(before[:, :6], after[:, :6])
    assert not torch.allclose(before[:, 6:], after[:, 6:])

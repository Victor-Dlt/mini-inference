"""RoPE must rotate queries and keys exactly like the Hugging Face reference."""

import torch
from transformers import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding, apply_rotary_pos_emb

from inference_engine.rope import apply_rope, compute_angles

THETA = 1_000_000.0


def test_apply_rope_matches_hugging_face():
    torch.manual_seed(0)
    batch, seq_len, head_dim = 2, 50, 64
    q = torch.randn(batch, 14, seq_len, head_dim)
    k = torch.randn(batch, 2, seq_len, head_dim)
    config = Qwen2Config(
        hidden_size=896,
        num_attention_heads=14,
        num_key_value_heads=2,
        rope_parameters={"rope_type": "default", "rope_theta": THETA},
    )
    cos, sin = Qwen2RotaryEmbedding(config)(q, torch.arange(seq_len)[None])
    expected_q, expected_k = apply_rotary_pos_emb(q, k, cos, sin)

    angles = compute_angles(head_dim, seq_len, THETA)

    torch.testing.assert_close(apply_rope(q, angles), expected_q, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(apply_rope(k, angles), expected_k, atol=1e-5, rtol=1e-5)


def test_dot_product_depends_only_on_distance():
    torch.manual_seed(0)
    q, k = torch.randn(64), torch.randn(64)
    angles = compute_angles(64, 200, THETA)

    def score(q_position: int, k_position: int) -> torch.Tensor:
        return apply_rope(q, angles[q_position]) @ apply_rope(k, angles[k_position])

    torch.testing.assert_close(score(3, 5), score(103, 105), atol=1e-4, rtol=1e-4)

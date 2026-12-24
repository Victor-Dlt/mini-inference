"""The assembled model must match the Hugging Face reference."""

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2RotaryEmbedding

from inference_engine.config import Config
from inference_engine.model import Block, Model
from inference_engine.rope import compute_angles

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


def test_block_matches_hugging_face():
    torch.manual_seed(0)
    seq_len = 10
    hf_config = Qwen2Config(
        hidden_size=896,
        intermediate_size=4864,
        num_attention_heads=14,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0},
        attn_implementation="eager",
    )
    ours, reference = Block(CONFIG), Qwen2DecoderLayer(hf_config, layer_idx=0)
    ours.load_state_dict(reference.state_dict())
    x = torch.randn(2, seq_len, 896)
    causal_mask = torch.full((1, 1, seq_len, seq_len), float("-inf")).triu(1)

    expected = reference(
        x,
        attention_mask=causal_mask,
        position_embeddings=Qwen2RotaryEmbedding(hf_config)(x, torch.arange(seq_len)[None]),
    )

    actual = ours(x, compute_angles(64, seq_len, 1_000_000.0))
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_small_model_matches_hugging_face():
    """Same architecture as Qwen2.5-0.5B, but tiny so that it also runs in CI."""
    torch.manual_seed(0)
    sizes = dict(
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        num_hidden_layers=3,
        vocab_size=100,
        rms_norm_eps=1e-6,
    )
    hf_config = Qwen2Config(
        **sizes,
        rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0},
        tie_word_embeddings=True,
    )
    reference = Qwen2ForCausalLM(hf_config).eval()
    ours = Model(Config(**sizes, rope_theta=1_000_000.0))
    ours.load_state_dict(reference.model.state_dict())
    token_ids = torch.randint(0, 100, (2, 12))

    expected = reference(token_ids).logits

    torch.testing.assert_close(ours(token_ids), expected, atol=1e-5, rtol=1e-5)

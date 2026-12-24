"""The parameter count derived from the config must match the real weights."""

from math import prod
from pathlib import Path

import pytest
from safetensors import safe_open

from inference_engine.config import Config, count_params, load_config

MODEL_DIR = Path(__file__).parent.parent / "models" / "Qwen2.5-0.5B"


def test_count_params_known_total():
    config = Config(
        hidden_size=896,
        num_attention_heads=14,
        num_key_value_heads=2,
        intermediate_size=4864,
        num_hidden_layers=24,
        vocab_size=151936,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
    )

    assert count_params(config) == 494032768


@pytest.mark.weights
def test_count_params_matches_safetensors():
    config = load_config(str(MODEL_DIR / "config.json"))

    with safe_open(MODEL_DIR / "model.safetensors", framework="pt") as weights:
        names = list(weights.keys())
        total = sum(prod(weights.get_slice(name).get_shape()) for name in names)

    assert "lm_head.weight" not in names
    assert count_params(config) == total

"""Greedy generation must produce exactly the same tokens as Hugging Face."""

from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from inference_engine.config import Config
from inference_engine.generate import generate
from inference_engine.loader import load_model
from inference_engine.model import Model

MODEL_DIR = Path(__file__).parent.parent / "models" / "Qwen2.5-0.5B"
PROMPTS = ["La capitale de la France est", "def fibonacci(n):\n", "Once upon a time"]


@pytest.mark.weights
def test_greedy_generation_matches_hugging_face():
    tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    reference = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32).eval()
    ours = load_model(str(MODEL_DIR)).eval()

    for prompt in PROMPTS:
        token_ids = torch.tensor([tokenizer.encode(prompt).ids])
        length = token_ids.shape[1] + 30

        # generate() has no stop condition yet, so the reference must not stop early either.
        expected = reference.generate(
            token_ids, max_new_tokens=30, min_new_tokens=30, do_sample=False
        )
        for use_cache in (False, True):
            actual = generate(ours, token_ids, max_new_tokens=30, use_cache=use_cache)

            assert actual.shape == (1, length)
            assert torch.equal(actual, expected)


def test_cache_gives_the_same_tokens_and_feeds_one_token_at_a_time():
    """Tiny random model, so that this also runs in CI."""
    torch.manual_seed(0)
    config = Config(
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        num_hidden_layers=3,
        vocab_size=100,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
    )
    model = Model(config)
    token_ids = torch.randint(0, 100, (1, 5))
    expected = generate(model, token_ids, max_new_tokens=20, use_cache=False)

    fed = []
    model.embed_tokens.register_forward_hook(lambda _, args, __: fed.append(args[0].shape[1]))
    actual = generate(model, token_ids, max_new_tokens=20, use_cache=True)

    assert torch.equal(actual, expected)
    assert fed == [5] + [1] * 19

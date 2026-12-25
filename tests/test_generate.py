"""Greedy generation must produce exactly the same tokens as Hugging Face."""

from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from inference_engine.generate import generate
from inference_engine.loader import load_model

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
        actual = generate(ours, token_ids, max_new_tokens=30)

        print(repr(tokenizer.decode(actual[0].tolist())))
        assert actual.shape == (1, length)
        assert torch.equal(actual, expected)

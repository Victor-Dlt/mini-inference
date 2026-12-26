"""Each sentence must generate the same tokens alone or inside a batch."""

from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer

from inference_engine.batch import pad_left
from inference_engine.generate import generate
from inference_engine.loader import load_model

MODEL_DIR = Path(__file__).parent.parent / "models" / "Qwen2.5-0.5B"
PROMPTS = ["La capitale de la France est", "def fibonacci(n):\n", "Once upon a time"]


@pytest.mark.weights
@pytest.mark.parametrize("use_cache", [False, True])
def test_batched_generation_matches_each_prompt_alone(use_cache):
    tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    model = load_model(str(MODEL_DIR)).eval()
    prompts = [tokenizer.encode(prompt).ids for prompt in PROMPTS]
    token_ids, pad_mask = pad_left(prompts, tokenizer.token_to_id("<|endoftext|>"))
    assert not pad_mask.all()  # the prompts must have different lengths

    batched = generate(model, token_ids, 30, use_cache=use_cache, pad_mask=pad_mask)

    for row, prompt in zip(batched, prompts, strict=True):
        all_real = torch.ones(1, len(prompt), dtype=torch.bool)
        alone = generate(model, torch.tensor([prompt]), 30, pad_mask=all_real)[0]
        assert torch.equal(row[-30:], alone[-30:])

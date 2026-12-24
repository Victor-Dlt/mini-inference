"""With the real weights, our logits must match Hugging Face in fp32."""

from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from inference_engine.loader import load_model

MODEL_DIR = Path(__file__).parent.parent / "models" / "Qwen2.5-0.5B"
PROMPTS = [
    "La capitale de la France est",
    "def fibonacci(n):\n    if n < 2:\n        return n\n",
    "The quick brown fox jumps over the lazy dog. " * 10,
]


@pytest.mark.weights
@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_logits_match_hugging_face(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS is not available")
    tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    reference = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32)
    reference = reference.to(device).eval()
    ours = load_model(str(MODEL_DIR)).to(device).eval()

    for prompt in PROMPTS:
        token_ids = torch.tensor([tokenizer.encode(prompt).ids], device=device)
        with torch.no_grad():
            actual, expected = ours(token_ids), reference(token_ids).logits

        max_gap = (actual - expected).abs().max().item()
        print(f"{device}, {token_ids.shape[1]} tokens: max gap {max_gap:.1e}")
        assert max_gap < 2e-4
        assert torch.equal(actual.argmax(-1), expected.argmax(-1))

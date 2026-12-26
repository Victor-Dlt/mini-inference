# mini-inference

[![CI](https://github.com/Victor-Dlt/mini-inference/actions/workflows/ci.yml/badge.svg)](https://github.com/Victor-Dlt/mini-inference/actions/workflows/ci.yml)

A small LLM inference engine written from scratch in PyTorch. It loads the real
[Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) weights and generates text.

The model code does not use `transformers`: that library is only a development dependency, used as
the reference in the tests.

I started this project after a deep learning course at Mines Paris, to understand the concepts in depth
by implementing them myself.

## Status

- [x] Model: RMSNorm, SwiGLU, RoPE, grouped-query attention, weight loading
- [x] Logits checked against Hugging Face, on CPU and MPS
- [x] Greedy generation
- [x] KV cache
- [x] Static batching
- [ ] INT8 and INT4 quantization
- [ ] GPU kernels (Triton)
- [ ] Benchmarks

## Quick start

Requires [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Victor-Dlt/mini-inference.git
cd mini-inference
uv sync
uv run python scripts/download_model.py
```

Save this as `example.py` and run it with `uv run python example.py`:

```python
import torch
from tokenizers import Tokenizer

from inference_engine.generate import generate
from inference_engine.loader import load_model

MODEL_DIR = "models/Qwen2.5-0.5B"

tokenizer = Tokenizer.from_file(f"{MODEL_DIR}/tokenizer.json")
model = load_model(MODEL_DIR)

token_ids = torch.tensor([tokenizer.encode("Once upon a time").ids])
output = generate(model, token_ids, max_new_tokens=30)
print(tokenizer.decode(output[0].tolist()))
```

```text
Once upon a time, there was a little girl named Lily. She loved to play with her toys and watch the stars. One day, she found a special toy that
```

## How it works

Token ids go through the embedding, 24 identical blocks and a final norm. The result is compared
with every row of the embedding matrix to get one score per vocabulary token.

Each block computes:

```text
x = x + attention(norm(x))
x = x + mlp(norm(x))
```

| File | Content |
|---|---|
| [`config.py`](src/inference_engine/config.py) | Model sizes read from `config.json`, parameter count |
| [`layers.py`](src/inference_engine/layers.py) | RMSNorm and the SwiGLU MLP |
| [`rope.py`](src/inference_engine/rope.py) | Rotary position embeddings |
| [`attention.py`](src/inference_engine/attention.py) | Causal attention, 14 query heads sharing 2 key/value heads |
| [`cache.py`](src/inference_engine/cache.py) | Keys and values of past tokens, stored per layer |
| [`model.py`](src/inference_engine/model.py) | One block, then the full model |
| [`loader.py`](src/inference_engine/loader.py) | Safetensors weights into the model |
| [`generate.py`](src/inference_engine/generate.py) | Greedy generation |

Two details specific to this model:

- **No `lm_head.weight` in the checkpoint.** The output layer reuses the embedding matrix, which
  saves 136 million parameters.
- **Biases are not in `config.json`.** Only the query, key and value projections have one.

## Checks against Hugging Face

Each component is tested against its `transformers` equivalent with the same weights and inputs.
The full model is then compared using the real weights in fp32:

| Prompt length | Largest logit gap, CPU | Largest logit gap, MPS |
|---|---|---|
| 7 tokens | 5.8e-05 | 3.3e-05 |
| 15 tokens | 8.4e-05 | 3.9e-05 |
| 101 tokens | 2.0e-04 | 1.4e-04 |

Measured on an Apple M4 Pro with PyTorch 2.16. On the 101-token prompt, logits reach about 27, and running both models in fp64 on CPU reduces the gap to 1.8e-05, which points to rounding. The top token is the same at every position.

Greedy generation gives exactly the same 30 tokens as Hugging Face on three prompts, with and without the KV cache (CPU).

## KV cache

Without a cache, every new token recomputes the whole sequence. With it, the keys and values of past
tokens are stored, and only the new token goes through the model. The output tokens are the same.

| New tokens | Without cache | With cache | Speedup |
|---|---|---|---|
| 50 | 27.0 tok/s | 55.4 tok/s | 2.1x |
| 200 | 16.1 tok/s | 48.3 tok/s | 3.0x |
| 400 | 10.2 tok/s | 48.6 tok/s | 4.8x |

Apple M4 Pro, MPS, fp32, 4-token prompt, median of 3 runs. Cached runs varied by up to about 40%
between the fastest and the slowest, so read these as orders of magnitude.

## Tests

```bash
uv run pytest                     # everything, needs the downloaded model
uv run pytest -m "not weights"    # what CI runs, no download needed
```

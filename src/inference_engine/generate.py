import torch

from inference_engine.cache import KVCache
from inference_engine.model import Model


@torch.no_grad()
def generate(
    model: Model, token_ids: torch.Tensor, max_new_tokens: int, use_cache: bool = True
) -> torch.Tensor:

    cache = KVCache(len(model.layers)) if use_cache else None

    input = token_ids

    for _ in range(max_new_tokens):
        next_token = model(input, cache)[:, -1].argmax(dim=-1, keepdim=True)
        token_ids = torch.cat([token_ids, next_token], dim=1)
        input = next_token if use_cache else token_ids

    return token_ids

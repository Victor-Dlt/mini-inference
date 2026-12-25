import torch

from inference_engine.model import Model


@torch.no_grad()
def generate(model: Model, token_ids: torch.Tensor, max_new_tokens: int) -> torch.Tensor:

    for _ in range(max_new_tokens):
        next_token = model(token_ids)[:, -1].argmax(dim=-1, keepdim=True)
        token_ids = torch.cat([token_ids, next_token], dim=1)

    return token_ids

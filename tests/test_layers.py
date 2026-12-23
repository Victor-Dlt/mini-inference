"""Each layer must give the same output as the Hugging Face reference."""

import torch
from transformers import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2MLP, Qwen2RMSNorm

from inference_engine.layers import MLP, RMSNorm


def test_rmsnorm_matches_hugging_face():
    torch.manual_seed(0)
    dim, eps = 896, 1e-6
    ours, reference = RMSNorm(dim, eps), Qwen2RMSNorm(dim, eps=eps)
    weight = torch.randn(dim)
    ours.load_state_dict({"weight": weight})
    reference.load_state_dict({"weight": weight})
    x = torch.randn(2, 5, dim)

    torch.testing.assert_close(ours(x), reference(x), atol=1e-5, rtol=1e-5)


def test_mlp_matches_hugging_face():
    torch.manual_seed(0)
    hidden_size, intermediate_size = 896, 4864
    config = Qwen2Config(
        hidden_size=hidden_size, intermediate_size=intermediate_size, hidden_act="silu"
    )
    ours, reference = MLP(hidden_size, intermediate_size), Qwen2MLP(config)
    ours.load_state_dict(reference.state_dict())
    x = torch.randn(2, 5, hidden_size)

    torch.testing.assert_close(ours(x), reference(x), atol=1e-5, rtol=1e-5)

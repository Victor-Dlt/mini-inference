"""Each layer must give the same output as the Hugging Face reference."""

import torch
from transformers.models.qwen2.modeling_qwen2 import Qwen2RMSNorm

from inference_engine.layers import RMSNorm


def test_rmsnorm_matches_hugging_face():
    torch.manual_seed(0)
    dim, eps = 896, 1e-6
    ours, reference = RMSNorm(dim, eps), Qwen2RMSNorm(dim, eps=eps)
    weight = torch.randn(dim)
    ours.load_state_dict({"weight": weight})
    reference.load_state_dict({"weight": weight})
    x = torch.randn(2, 5, dim)

    torch.testing.assert_close(ours(x), reference(x), atol=1e-5, rtol=1e-5)

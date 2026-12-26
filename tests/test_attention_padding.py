import pytest
import torch

from inference_engine.attention import Attention
from inference_engine.cache import KVCache
from inference_engine.config import Config
from inference_engine.rope import compute_angles

CONFIG = Config(
    hidden_size=32,
    num_attention_heads=4,
    num_key_value_heads=2,
    intermediate_size=64,
    num_hidden_layers=1,
    vocab_size=10,
    rms_norm_eps=1e-6,
    rope_theta=1e6,
)


@pytest.mark.parametrize("chunks", [[5], [4, 1], [3, 1, 1]])
@torch.no_grad()
def test_padding_does_not_change_real_tokens(chunks):
    torch.manual_seed(0)
    attention = Attention(CONFIG)
    angles = compute_angles(8, 5, CONFIG.rope_theta)
    short, long = torch.randn(1, 3, 32), torch.randn(1, 5, 32)
    x = torch.cat([torch.cat([torch.randn(1, 2, 32), short], dim=1), long])
    pad_mask = torch.tensor([[False, False, True, True, True], [True] * 5])

    cache, start, outputs = KVCache(1), 0, []
    for size in chunks:
        end = start + size
        outputs.append(
            attention(x[:, start:end], angles[start:end], cache, 0, pad_mask=pad_mask[:, :end])
        )
        start = end
    output = torch.cat(outputs, dim=1)

    assert not output.isnan().any()
    torch.testing.assert_close(output[0, 2:], attention(short, angles[:3])[0], atol=1e-5, rtol=0)
    torch.testing.assert_close(output[1], attention(long, angles)[0], atol=1e-5, rtol=0)

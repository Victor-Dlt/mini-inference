"""The KV cache must keep every past key and value, in order, for each layer."""

import torch

from inference_engine.cache import KVCache


def test_update_appends_new_tokens_in_order():
    torch.manual_seed(0)
    k, v = torch.randn(2, 2, 6, 64), torch.randn(2, 2, 6, 64)
    cache = KVCache(num_layers=3)

    cache.update(0, k[:, :, :4], v[:, :, :4])
    cache.update(0, k[:, :, 4:5], v[:, :, 4:5])
    all_k, all_v = cache.update(0, k[:, :, 5:], v[:, :, 5:])

    assert torch.equal(all_k, k)
    assert torch.equal(all_v, v)


def test_layers_do_not_share_their_cache():
    cache = KVCache(num_layers=3)
    first, second = torch.zeros(1, 2, 5, 64), torch.ones(1, 2, 5, 64)

    cache.update(0, first, first)
    k, v = cache.update(1, second, second)

    assert torch.equal(k, second)
    assert torch.equal(v, second)
    assert torch.equal(cache.keys[0], first)
    assert cache.keys[2] is None

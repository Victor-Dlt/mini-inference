import torch

from inference_engine.batch import pad_left


def test_pads_on_the_left():
    token_ids, mask = pad_left([[1, 2], [3, 4, 5, 6]], pad_id=0)
    assert token_ids.tolist() == [[0, 0, 1, 2], [3, 4, 5, 6]]
    assert mask.tolist() == [[False, False, True, True], [True, True, True, True]]
    assert token_ids.dtype == torch.int64
    assert mask.dtype == torch.bool


def test_real_token_equal_to_pad_id_is_kept():
    _, mask = pad_left([[0, 1], [3, 4, 5]], pad_id=0)
    assert mask.tolist() == [[False, True, True], [True, True, True]]

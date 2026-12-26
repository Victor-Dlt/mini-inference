import torch

from inference_engine.batch import pad_left
from inference_engine.config import Config
from inference_engine.model import Model


@torch.no_grad()
def test_batched_sentences_match_each_sentence_alone():
    torch.manual_seed(0)
    config = Config(
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        num_hidden_layers=3,
        vocab_size=50,
        rms_norm_eps=1e-6,
        rope_theta=1e6,
    )
    model = Model(config)
    sentences = [[1, 2, 3], [4, 5, 6, 7, 8]]
    token_ids, pad_mask = pad_left(sentences, pad_id=0)

    logits = model(token_ids, pad_mask=pad_mask)

    assert not logits.isnan().any()
    for row, sentence in zip(logits, sentences, strict=True):
        alone = model(torch.tensor([sentence]))[0]
        torch.testing.assert_close(row[-len(sentence) :], alone, atol=1e-4, rtol=0)

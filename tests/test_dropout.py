import torch

from pocketgpt.feed_forward import FeedForward
from pocketgpt.multi_head_attention import MultiHeadCausalSelfAttention
from pocketgpt.transformer import TransformerLanguageModel


def make_model(dropout):
    torch.manual_seed(0)
    return TransformerLanguageModel(
        vocab_size=50, embedding_dim=16, num_heads=2, context_length=8, num_layers=2, dropout=dropout
    )


def test_dropout_makes_training_passes_random():
    model = make_model(dropout=0.5)
    model.train()
    ids = torch.randint(0, 50, (2, 8))
    a, _ = model(ids)
    b, _ = model(ids)
    assert not torch.allclose(a, b)


def test_eval_mode_turns_dropout_off():
    model = make_model(dropout=0.5)
    model.eval()
    ids = torch.randint(0, 50, (2, 8))
    a, _ = model(ids)
    b, _ = model(ids)
    assert torch.equal(a, b)


def test_zero_dropout_gives_the_same_model_as_before():
    ids = torch.randint(0, 50, (2, 8))
    with_zero, _ = make_model(dropout=0.0)(ids)
    torch.manual_seed(0)
    plain = TransformerLanguageModel(vocab_size=50, embedding_dim=16, num_heads=2, context_length=8, num_layers=2)
    without, _ = plain(ids)
    assert torch.equal(with_zero, without)


def test_dropped_numbers_are_zero_and_the_rest_are_scaled_up():
    # nn.Dropout zeroes each number with probability p and multiplies the
    # rest by 1 / (1 - p). That keeps the average the same, so the layer
    # after it sees numbers of the same size in training and in eval.
    torch.manual_seed(0)
    layer = FeedForward(embedding_dim=8, dropout=0.25)
    layer.train()
    clean = layer.contract(torch.nn.functional.gelu(layer.expand(torch.ones(1, 8))))
    dropped = layer(torch.ones(1, 8))
    kept = dropped != 0
    assert torch.allclose(dropped[kept], clean[kept] / 0.75)


def test_dropped_attention_weights_still_never_reach_the_future():
    torch.manual_seed(0)
    layer = MultiHeadCausalSelfAttention(embedding_dim=8, num_heads=2, context_length=6, dropout=0.5)
    layer.train()
    x = torch.randn(1, 6, 8)
    changed = x.clone()
    changed[0, 4] = torch.randn(8)
    torch.manual_seed(1)
    a = layer(x)
    torch.manual_seed(1)
    b = layer(changed)
    assert torch.allclose(a[0, :4], b[0, :4], atol=1e-6)

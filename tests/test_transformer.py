import math

import pytest
import torch

from pocketgpt.transformer import TransformerLanguageModel


def make_model(**overrides):
    torch.manual_seed(0)
    settings = {"vocab_size": 256, "embedding_dim": 32, "num_heads": 1, "context_length": 16}
    settings.update(overrides)
    return TransformerLanguageModel(**settings)


def test_output_shapes():
    model = make_model()
    logits, loss = model(torch.randint(0, 256, (4, 16)))
    assert logits.shape == (4, 16, 256)
    assert loss is None


def test_initial_loss_is_close_to_uniform_guess():
    model = make_model(residual=False)
    ids = torch.randint(0, 256, (16, 16))
    targets = torch.randint(0, 256, (16, 16))
    _, loss = model(ids, targets)
    assert abs(loss.item() - math.log(256)) < 0.01


@pytest.mark.parametrize("num_heads", [1, 4])
def test_starting_scores_have_variance_close_to_one(num_heads):
    # If the starting scores were all near zero, every row of weights would
    # be a flat average and the head could get stuck. See _init_weights.
    model = make_model(embedding_dim=64, num_heads=num_heads, context_length=64, position="none")
    x = model.token_embedding(torch.randint(0, 256, (32, 64)))
    attention = model.blocks[0].attention
    q = attention._split_heads(attention.query(x))
    k = attention._split_heads(attention.key(x))
    scores = q @ k.transpose(-2, -1) / attention.head_size**0.5
    assert 0.7 < scores.var().item() < 1.3


def test_prediction_can_depend_on_earlier_tokens():
    # This is what the bigram model could not do: same last token, different
    # history, different prediction.
    model = make_model(vocab_size=10, embedding_dim=8, num_heads=1)
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 1)
    a, _ = model(torch.tensor([[1, 2, 3, 4]]))
    b, _ = model(torch.tensor([[9, 9, 9, 4]]))
    assert not torch.allclose(a[0, -1], b[0, -1])


def test_learns_a_pattern_that_needs_the_earlier_token():
    # Sequences look like [a, 0, a, 0, ...] for a random a. After a 0 the
    # right answer is whatever came two steps back, and a bigram model can't
    # know that: after 0 it can only guess. Attention can look back and copy it.
    torch.manual_seed(0)
    model = make_model(vocab_size=8, embedding_dim=16, num_heads=1, context_length=8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for _ in range(400):
        a = torch.randint(1, 8, (64, 1))
        seq = torch.cat([a, torch.zeros_like(a)] * 5, dim=1)  # (64, 10)
        _, loss = model(seq[:, :8], seq[:, 1:9])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    a = torch.arange(1, 8)[:, None]
    seq = torch.cat([a, torch.zeros_like(a)] * 4, dim=1)
    logits, _ = model(seq)
    # Positions 3, 5 and 7 hold a 0, so the next token should be a.
    for t in (3, 5, 7):
        assert torch.equal(logits[:, t].argmax(dim=-1), a[:, 0])


def test_without_positions_the_order_of_earlier_tokens_does_not_matter():
    model = make_model(position="none")
    ids = torch.tensor([[5, 9, 2, 7, 3]])
    shuffled = torch.tensor([[2, 7, 5, 9, 3]])
    a, _ = model(ids)
    b, _ = model(shuffled)
    assert torch.allclose(a[0, -1], b[0, -1], atol=1e-5)


@pytest.mark.parametrize("position", ["learned", "sinusoidal"])
def test_with_positions_the_order_of_earlier_tokens_matters(position):
    model = make_model(position=position)
    if position == "learned":
        # The table starts tiny. Make it full size so the effect is easy to see.
        with torch.no_grad():
            model.position_encoding.table.weight.normal_(0, 1)
    ids = torch.tensor([[5, 9, 2, 7, 3]])
    shuffled = torch.tensor([[2, 7, 5, 9, 3]])
    a, _ = model(ids)
    b, _ = model(shuffled)
    assert not torch.allclose(a[0, -1], b[0, -1], atol=1e-5)


@pytest.mark.parametrize("position", ["none", "learned", "sinusoidal"])
def test_initial_loss_is_close_to_uniform_guess_for_every_position_kind(position):
    # Each residual add makes x bigger: variance about 1 after the embeddings,
    # about 2 after the feed-forward layer adds its output, and nearly 4 with
    # sine waves on top. Bigger x means slightly bigger first scores, so the
    # loss starts a little above ln(256). About 0.03 above in the worst case.
    model = make_model(position=position)
    _, loss = model(torch.randint(0, 256, (16, 16)), torch.randint(0, 256, (16, 16)))
    assert abs(loss.item() - math.log(256)) < 0.05


@pytest.mark.parametrize("feed_forward", [None, "gelu", "relu", "linear"])
def test_initial_loss_is_close_to_uniform_guess_with_or_without_feed_forward(feed_forward):
    # See the test above for why the loss starts a little above ln(256).
    model = make_model(feed_forward=feed_forward)
    _, loss = model(torch.randint(0, 256, (16, 16)), torch.randint(0, 256, (16, 16)))
    assert abs(loss.item() - math.log(256)) < 0.05


def test_feed_forward_none_leaves_the_layer_out():
    assert make_model(feed_forward=None).blocks[0].feed_forward is None

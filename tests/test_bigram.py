import math

import torch

from pocketgpt.bigram import BigramLanguageModel
from pocketgpt.loss import next_token_loss


def test_output_shapes():
    model = BigramLanguageModel(vocab_size=256, embedding_dim=32)
    ids = torch.randint(0, 256, (4, 10))
    logits, loss = model(ids)
    assert logits.shape == (4, 10, 256)
    assert loss is None


def test_initial_loss_is_close_to_uniform_guess():
    torch.manual_seed(0)
    model = BigramLanguageModel(vocab_size=256, embedding_dim=64)
    ids = torch.randint(0, 256, (16, 32))
    targets = torch.randint(0, 256, (16, 32))
    _, loss = model(ids, targets)
    assert abs(loss.item() - math.log(256)) < 0.01


def test_logits_at_a_position_depend_only_on_that_token():
    torch.manual_seed(0)
    model = BigramLanguageModel(vocab_size=50, embedding_dim=8)
    a = torch.tensor([[1, 2, 3, 4]])
    b = torch.tensor([[9, 9, 9, 4]])  # same last token, different history
    logits_a, _ = model(a)
    logits_b, _ = model(b)
    assert torch.allclose(logits_a[0, -1], logits_b[0, -1])


def test_only_embedding_rows_of_seen_tokens_get_a_gradient():
    torch.manual_seed(0)
    model = BigramLanguageModel(vocab_size=10, embedding_dim=4)
    ids = torch.tensor([[2, 5, 2]])
    targets = torch.tensor([[5, 2, 7]])
    _, loss = model(ids, targets)
    loss.backward()
    row_has_grad = model.token_embedding.weight.grad.abs().sum(dim=1) > 0
    assert row_has_grad.nonzero().flatten().tolist() == [2, 5]


def test_loss_gradient_wrt_logits_is_probs_minus_onehot():
    logits = torch.tensor([[[2.0, 1.0, 0.0]]], requires_grad=True)
    targets = torch.tensor([[0]])
    next_token_loss(logits, targets).backward()
    probs = torch.softmax(logits.detach()[0, 0], dim=-1)
    expected = probs - torch.tensor([1.0, 0.0, 0.0])
    assert torch.allclose(logits.grad[0, 0], expected)


def test_training_recovers_the_empirical_bigram_table():
    # Make a long sequence from a known 4-token chain and train on it. Then
    # check that the model's p(next | current) matches the counts in the
    # data. Those counts are the best bigram table possible for this data.
    torch.manual_seed(0)
    true_table = torch.tensor(
        [
            [0.1, 0.6, 0.2, 0.1],
            [0.5, 0.1, 0.1, 0.3],
            [0.25, 0.25, 0.25, 0.25],
            [0.0, 0.0, 0.9, 0.1],
        ]
    )
    seq = [0]
    for _ in range(20_000):
        seq.append(torch.multinomial(true_table[seq[-1]], 1).item())
    seq = torch.tensor(seq)

    counts = torch.zeros(4, 4)
    counts.index_put_((seq[:-1], seq[1:]), torch.ones(len(seq) - 1), accumulate=True)
    empirical = counts / counts.sum(dim=1, keepdim=True)

    model = BigramLanguageModel(vocab_size=4, embedding_dim=4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.05, weight_decay=0.0)
    x, y = seq[None, :-1], seq[None, 1:]
    for _ in range(500):
        _, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    logits, _ = model(torch.arange(4)[None, :])
    learned = torch.softmax(logits[0], dim=-1)
    # Token 3 is never followed by 0 or 1 in this chain. The model can push
    # those probabilities close to zero but never all the way. The tolerance
    # allows for that.
    assert torch.allclose(learned, empirical, atol=0.02)

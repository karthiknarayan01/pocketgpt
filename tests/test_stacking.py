import torch

from pocketgpt.transformer import TransformerLanguageModel


def make_model(num_layers, **overrides):
    torch.manual_seed(0)
    settings = {"vocab_size": 50, "embedding_dim": 16, "num_heads": 2, "context_length": 8}
    settings.update(overrides)
    return TransformerLanguageModel(num_layers=num_layers, **settings)


def test_every_block_has_its_own_weights():
    model = make_model(num_layers=3)
    assert len(model.blocks) == 3
    first, second = model.blocks[0].attention.query.weight, model.blocks[1].attention.query.weight
    assert first.data_ptr() != second.data_ptr()
    assert not torch.equal(first, second)


def test_parameter_count_grows_by_one_block_per_layer():
    one = sum(p.numel() for p in make_model(num_layers=1).parameters())
    three = sum(p.numel() for p in make_model(num_layers=3).parameters())
    block = sum(p.numel() for p in make_model(num_layers=1).blocks[0].parameters())
    assert three - one == 2 * block


def test_changing_a_later_token_never_changes_an_earlier_prediction_through_the_stack():
    model = make_model(num_layers=3)
    ids = torch.randint(0, 50, (1, 8))
    changed = ids.clone()
    changed[0, 6] = (changed[0, 6] + 1) % 50
    a, _ = model(ids)
    b, _ = model(changed)
    assert torch.allclose(a[0, :6], b[0, :6], atol=1e-5)


def induction_batch(n, generator=None, vocab_size=16, length=17):
    # Random filler, then a run of 4 to 8 different tokens, then the same
    # run again. Inside the second copy, the next token is whatever followed
    # the current token in the first copy. The run's length changes from
    # sequence to sequence, so "look a fixed number of positions back" won't
    # work.
    seqs = []
    for _ in range(n):
        run_length = int(torch.randint(4, 9, (1,), generator=generator))
        run = torch.randperm(vocab_size, generator=generator)[:run_length]
        filler = torch.randint(0, vocab_size, (length - 2 * run_length,), generator=generator)
        seqs.append(torch.cat([filler, run, run]))
    return torch.stack(seqs)


def induction_accuracy(num_layers, steps=600):
    # Attention only, no feed-forward layer, so the only difference between
    # the two models is how many rounds of attention they get.
    model = make_model(num_layers, vocab_size=16, embedding_dim=32, context_length=16, feed_forward=None)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(steps):
        seqs = induction_batch(64)
        _, loss = model(seqs[:, :-1], seqs[:, 1:])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    seqs = induction_batch(512, generator=torch.Generator().manual_seed(123))
    with torch.no_grad():
        logits, _ = model(seqs[:, :-1])
    # The last 3 predictions are always inside the second copy.
    return (logits[:, -3:].argmax(dim=-1) == seqs[:, -3:]).float().mean().item()


def test_one_layer_cannot_copy_the_token_that_came_after_last_time():
    # One round of attention can find the earlier copy of the current token.
    # But what it brings back is that token, not the one after it.
    assert induction_accuracy(num_layers=1) < 0.5


def test_two_layers_can_copy_the_token_that_came_after_last_time():
    # Layer 1: every position takes in the token just before it.
    # Layer 2: the current token looks for the position whose "token just
    # before me" matches it, and brings back that position's own token.
    assert induction_accuracy(num_layers=2) > 0.95

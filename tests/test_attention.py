import torch

from pocketgpt.attention import CausalSelfAttentionHead


def make_head(seed=0, embedding_dim=8, head_size=8, context_length=10):
    torch.manual_seed(seed)
    head = CausalSelfAttentionHead(embedding_dim, head_size, context_length)
    # Bigger weights than the default so the scores differ a lot between
    # positions. That makes the checks below meaningful.
    with torch.no_grad():
        for p in head.parameters():
            p.normal_(0, 1)
    return head


def test_output_shape():
    head = make_head(head_size=5)
    assert head(torch.randn(3, 6, 8)).shape == (3, 6, 5)


def test_weights_are_zero_above_the_diagonal_and_rows_add_up_to_one():
    head = make_head()
    weights = head.attention_weights(torch.randn(2, 6, 8))
    future = ~torch.tril(torch.ones(6, 6, dtype=torch.bool))
    assert torch.all(weights[:, future] == 0)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 6))


def test_first_position_can_only_look_at_itself():
    head = make_head()
    weights = head.attention_weights(torch.randn(1, 6, 8))
    assert weights[0, 0, 0].item() == 1.0


def test_changing_a_later_position_never_changes_an_earlier_output():
    head = make_head()
    x = torch.randn(1, 6, 8)
    changed = x.clone()
    changed[0, 4] = torch.randn(8)
    out, out_changed = head(x), head(changed)
    assert torch.allclose(out[0, :4], out_changed[0, :4])
    assert not torch.allclose(out[0, 4], out_changed[0, 4])


def test_order_of_earlier_positions_does_not_matter():
    # Shuffle positions 0..4 and keep position 5 where it is. The output at
    # position 5 stays the same: one attention head can't tell the order of
    # what it looks at.
    head = make_head()
    x = torch.randn(1, 6, 8)
    shuffled = x[:, [3, 0, 4, 1, 2, 5]]
    assert torch.allclose(head(x)[0, 5], head(shuffled)[0, 5], atol=1e-6)


def test_scaling_keeps_scores_at_variance_one_for_unit_variance_queries_and_keys():
    # The reason for dividing by sqrt(H). Random q and k with variance-1
    # numbers give dot products with variance H. After dividing by sqrt(H)
    # the variance is back to 1.
    torch.manual_seed(0)
    head_size = 64
    q = torch.randn(20_000, head_size)
    k = torch.randn(20_000, head_size)
    raw = (q * k).sum(dim=-1)
    assert abs(raw.var().item() - head_size) < 3
    assert abs((raw / head_size**0.5).var().item() - 1) < 0.05


def test_rejects_more_positions_than_it_was_built_for():
    head = make_head(context_length=4)
    try:
        head(torch.randn(1, 5, 8))
    except ValueError:
        return
    raise AssertionError("expected a ValueError")

import pytest
import torch

from pocketgpt.attention import CausalSelfAttentionHead
from pocketgpt.multi_head_attention import MultiHeadCausalSelfAttention


def make_layer(seed=0, embedding_dim=12, num_heads=3, context_length=10):
    torch.manual_seed(seed)
    layer = MultiHeadCausalSelfAttention(embedding_dim, num_heads, context_length)
    # Bigger weights than the model uses, so the heads' weights differ a lot
    # between positions and the checks below mean something.
    with torch.no_grad():
        for p in layer.parameters():
            p.normal_(0, 1)
    return layer


def test_output_has_the_same_shape_as_the_input():
    layer = make_layer()
    assert layer(torch.randn(2, 7, 12)).shape == (2, 7, 12)


def test_each_head_gets_its_own_masked_grid_of_weights():
    layer = make_layer()
    weights = layer.attention_weights(torch.randn(2, 6, 12))
    assert weights.shape == (2, 3, 6, 6)
    future = ~torch.tril(torch.ones(6, 6, dtype=torch.bool))
    assert torch.all(weights[..., future] == 0)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 3, 6))


def test_heads_look_at_different_positions():
    layer = make_layer()
    weights = layer.attention_weights(torch.randn(1, 6, 12))
    assert not torch.allclose(weights[0, 0], weights[0, 1])


def test_same_result_as_separate_heads_put_side_by_side():
    # Build 3 separate single heads from PR #2 and give each one its slice of
    # the big query, key and value matrices. Running them one by one,
    # concatenating, and applying the output projection must match the
    # batched layer exactly.
    layer = make_layer(embedding_dim=12, num_heads=3)
    heads = []
    for h in range(3):
        head = CausalSelfAttentionHead(embedding_dim=12, head_size=4, context_length=10)
        rows = slice(4 * h, 4 * (h + 1))
        with torch.no_grad():
            head.query.weight.copy_(layer.query.weight[rows])
            head.key.weight.copy_(layer.key.weight[rows])
            head.value.weight.copy_(layer.value.weight[rows])
        heads.append(head)

    x = torch.randn(2, 7, 12)
    one_by_one = layer.output(torch.cat([head(x) for head in heads], dim=-1))
    assert torch.allclose(layer(x), one_by_one, atol=1e-5)


def test_changing_a_later_position_never_changes_an_earlier_output():
    layer = make_layer()
    x = torch.randn(1, 6, 12)
    changed = x.clone()
    changed[0, 4] = torch.randn(12)
    assert torch.allclose(layer(x)[0, :4], layer(changed)[0, :4], atol=1e-6)


def test_embedding_dim_must_split_evenly_into_heads():
    with pytest.raises(ValueError):
        MultiHeadCausalSelfAttention(embedding_dim=10, num_heads=3, context_length=8)

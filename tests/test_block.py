import pytest
import torch

from pocketgpt.block import TransformerBlock


def test_a_block_keeps_the_shape_so_blocks_can_be_stacked():
    block = TransformerBlock(embedding_dim=16, num_heads=2, context_length=8)
    x = torch.randn(3, 8, 16)
    assert block(x).shape == x.shape
    assert block(block(x)).shape == x.shape


def test_changing_a_later_position_never_changes_an_earlier_output():
    torch.manual_seed(0)
    block = TransformerBlock(embedding_dim=16, num_heads=2, context_length=8)
    x = torch.randn(1, 8, 16)
    changed = x.clone()
    changed[0, 5] = torch.randn(16)
    assert torch.allclose(block(x)[0, :5], block(changed)[0, :5], atol=1e-6)


def test_unknown_norm_placement_is_rejected():
    with pytest.raises(ValueError):
        TransformerBlock(embedding_dim=16, num_heads=2, context_length=8, norm="middle")

import pytest
import torch
from torch import nn

from pocketgpt.transformer import TransformerLanguageModel
from pocketgpt.layer_norm import LayerNorm


def test_worked_example():
    # [2, 4, 6, 8]: mean 5, variance (9 + 1 + 1 + 9) / 4 = 5, std 2.236.
    out = LayerNorm(4)(torch.tensor([[2.0, 4.0, 6.0, 8.0]]))
    assert torch.allclose(out, torch.tensor([[-1.342, -0.447, 0.447, 1.342]]), atol=1e-3)


def test_every_position_comes_out_with_average_0_and_variance_1():
    x = torch.randn(4, 10, 32) * 7 + 3
    out = LayerNorm(32)(x)
    assert torch.allclose(out.mean(dim=-1), torch.zeros(4, 10), atol=1e-5)
    assert torch.allclose(out.var(dim=-1, unbiased=False), torch.ones(4, 10), atol=1e-3)


def test_same_result_as_pytorchs_layer_norm():
    torch.manual_seed(0)
    ours = LayerNorm(16)
    theirs = nn.LayerNorm(16)
    with torch.no_grad():
        ours.gain.normal_()
        ours.bias.normal_()
        theirs.weight.copy_(ours.gain)
        theirs.bias.copy_(ours.bias)
    x = torch.randn(3, 5, 16) * 4
    assert torch.allclose(ours(x), theirs(x), atol=1e-5)


def test_scaling_or_shifting_the_input_does_not_change_the_output():
    torch.manual_seed(0)
    norm = LayerNorm(16)
    x = torch.randn(2, 6, 16)
    assert torch.allclose(norm(x * 10 + 5), norm(x), atol=1e-4)


def test_each_position_is_normalized_on_its_own():
    norm = LayerNorm(8)
    x = torch.randn(1, 4, 8)
    changed = x.clone()
    changed[0, 2] *= 100
    assert torch.allclose(norm(x)[0, [0, 1, 3]], norm(changed)[0, [0, 1, 3]])


def test_a_vector_of_equal_numbers_does_not_divide_by_zero():
    out = LayerNorm(4)(torch.full((1, 4), 3.0))
    assert torch.all(torch.isfinite(out))
    assert torch.allclose(out, torch.zeros(1, 4))


def test_gain_and_bias_are_trained_and_start_as_one_and_zero():
    norm = LayerNorm(8)
    assert torch.equal(norm.gain, torch.ones(8))
    assert torch.equal(norm.bias, torch.zeros(8))
    assert {name for name, _ in norm.named_parameters()} == {"gain", "bias"}


def make_model(norm):
    torch.manual_seed(0)
    return TransformerLanguageModel(vocab_size=50, embedding_dim=16, num_heads=2, context_length=8, norm=norm)


def test_pre_norm_gives_the_output_layer_a_normalized_x():
    model = make_model("pre")
    seen = {}
    model.unembedding.register_forward_hook(lambda module, inputs, output: seen.update(x=inputs[0]))
    model(torch.randint(0, 50, (4, 8)))
    assert torch.allclose(seen["x"].var(dim=-1, unbiased=False), torch.ones(4, 8), atol=1e-3)


def test_post_norm_keeps_x_normalized_after_every_add():
    model = make_model("post")
    seen = {}
    model.blocks[0].feed_forward_norm.register_forward_hook(lambda module, inputs, output: seen.update(x=output))
    model(torch.randint(0, 50, (4, 8)))
    assert torch.allclose(seen["x"].var(dim=-1, unbiased=False), torch.ones(4, 8), atol=1e-3)


def test_only_pre_norm_has_a_final_norm():
    assert make_model("pre").final_norm is not None
    assert make_model("post").final_norm is None
    assert make_model("none").blocks[0].attention_norm is None


def test_unknown_norm_placement_is_rejected():
    with pytest.raises(ValueError):
        make_model("middle")

import pytest
import torch
import torch.nn.functional as F

from pocketgpt.feed_forward import FeedForward

XOR_INPUTS = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
XOR_TARGETS = torch.tensor([0, 1, 1, 0])


def train_on_xor(activation, seed=0, steps=500):
    # Inputs have 2 numbers, outputs have 2 numbers, read as scores for the
    # classes 0 and 1. The middle layer has 4 * 2 = 8 numbers.
    torch.manual_seed(seed)
    layer = FeedForward(embedding_dim=2, activation=activation)
    optimizer = torch.optim.Adam(layer.parameters(), lr=0.05)
    for _ in range(steps):
        loss = F.cross_entropy(layer(XOR_INPUTS), XOR_TARGETS)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    predictions = layer(XOR_INPUTS).argmax(dim=-1)
    return (predictions == XOR_TARGETS).float().mean().item()


def test_output_has_the_same_shape_as_the_input():
    layer = FeedForward(embedding_dim=16)
    assert layer(torch.randn(3, 7, 16)).shape == (3, 7, 16)


def test_each_position_is_handled_on_its_own():
    torch.manual_seed(0)
    layer = FeedForward(embedding_dim=16)
    h = torch.randn(1, 5, 16)
    changed = h.clone()
    changed[0, 2] = torch.randn(16)
    out, out_changed = layer(h), layer(changed)
    others = [0, 1, 3, 4]
    assert torch.allclose(out[0, others], out_changed[0, others])
    assert not torch.allclose(out[0, 2], out_changed[0, 2])


def test_learns_xor_with_gelu_every_time():
    assert all(train_on_xor("gelu", seed=seed) == 1.0 for seed in range(5))


def test_learns_xor_with_relu_most_of_the_time():
    # ReLU passes no gradient for negative inputs. A middle unit that is
    # negative for all four inputs never changes again: it's "dead". With
    # only 8 units, seed 0 starts with 3 dead and loses a 4th during
    # training, and the 4 that are left get stuck at 3 of 4 right. GELU
    # still passes a small gradient below zero, so its units can recover.
    results = [train_on_xor("relu", seed=seed) for seed in range(5)]
    assert sum(r == 1.0 for r in results) >= 4


def test_cannot_learn_xor_without_an_activation():
    # Without the activation the layer is one linear map, and no straight
    # line separates {01, 10} from {00, 11}. The best it can do is 3 of 4.
    for seed in range(3):
        assert train_on_xor("linear", seed=seed) <= 0.75


def test_without_an_activation_two_layers_are_one_matrix():
    # contract(expand(h)) = W2 (W1 h + b1) + b2 = (W2 W1) h + (W2 b1 + b2)
    torch.manual_seed(0)
    layer = FeedForward(embedding_dim=6, activation="linear")
    w1, b1 = layer.expand.weight, layer.expand.bias
    w2, b2 = layer.contract.weight, layer.contract.bias
    single_matrix = w2 @ w1  # (6, 6)
    single_bias = w2 @ b1 + b2
    h = torch.randn(4, 6)
    assert torch.allclose(layer(h), h @ single_matrix.T + single_bias, atol=1e-5)


def test_starting_output_is_about_the_same_size_as_the_input():
    torch.manual_seed(0)
    layer = FeedForward(embedding_dim=64, activation="relu")
    out = layer(torch.randn(4096, 64))
    assert 0.7 < out.var().item() < 1.3


def test_unknown_activation_is_rejected():
    with pytest.raises(ValueError):
        FeedForward(embedding_dim=8, activation="tanh")

import torch
from torch import nn

from pocketgpt.transformer import TransformerLanguageModel


def make_model(residual):
    # No layer norm here, so the residual is the only thing being tested.
    torch.manual_seed(0)
    return TransformerLanguageModel(
        vocab_size=50, embedding_dim=16, num_heads=2, context_length=8, residual=residual, norm="none"
    )


def silence_layers(model):
    # Zero the last matrix (and bias) of attention and of the feed-forward
    # layer, so both layers output exactly zero.
    with torch.no_grad():
        block = model.blocks[0]
        block.attention.output.weight.zero_()
        block.feed_forward.contract.weight.zero_()
        block.feed_forward.contract.bias.zero_()


def test_with_residual_silent_layers_pass_x_straight_through():
    # If the layers add nothing, x reaches the output layer unchanged. The
    # model is then just token + position embedding, then the output layer.
    model = make_model(residual=True)
    silence_layers(model)
    ids = torch.randint(0, 50, (2, 8))
    x = model.token_embedding(ids) + model.position_encoding(8)
    logits, _ = model(ids)
    assert torch.allclose(logits, model.unembedding(x), atol=1e-6)


def test_without_residual_silent_layers_wipe_x_out():
    # Without the residual each layer replaces x. A layer that outputs zero
    # throws away everything, so every score comes out zero.
    model = make_model(residual=False)
    silence_layers(model)
    logits, _ = model(torch.randint(0, 50, (2, 8)))
    assert torch.all(logits == 0)


def deep_stack_input_gradient(residual, depth=30):
    # 30 small layers in a row. Each one is a linear map with small weights
    # and a tanh, so each one shrinks the gradient that passes back through
    # it. Returns the size of the gradient that reaches the input.
    torch.manual_seed(0)
    layers = [nn.Linear(16, 16) for _ in range(depth)]
    with torch.no_grad():
        for layer in layers:
            layer.weight.normal_(0, 0.1)
            layer.bias.zero_()
    x = torch.randn(4, 16, requires_grad=True)
    h = x
    for layer in layers:
        out = torch.tanh(layer(h))
        h = h + out if residual else out
    h.sum().backward()
    return x.grad.norm().item()


def test_without_residual_the_gradient_dies_in_a_deep_stack():
    assert deep_stack_input_gradient(residual=False) < 1e-10


def test_with_residual_the_gradient_survives_a_deep_stack():
    # The gradient of h + f(h) with respect to h is 1 + f'(h). The "1" is a
    # direct path back to the input that never shrinks.
    assert deep_stack_input_gradient(residual=True) > 1.0


def test_model_can_be_moved_with_to():
    # nn.Module uses some method names of its own internally, and .to() is
    # one way to find out if a model accidentally overrides one.
    model = make_model(residual=True).to(torch.device("cpu"))
    logits, _ = model(torch.randint(0, 50, (1, 4)))
    assert logits.shape == (1, 4, 50)

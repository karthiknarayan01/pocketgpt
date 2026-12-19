import math

import pytest
import torch
from torch import nn

from pocketgpt.training import clip_gradients, learning_rate_at


def test_constant_schedule_never_changes():
    assert {learning_rate_at(s, 100, 3e-3, "constant") for s in range(100)} == {3e-3}


def test_warm_up_rises_in_a_straight_line_to_the_peak():
    rates = [learning_rate_at(s, 1000, 1.0, "cosine", warmup_steps=4) for s in range(4)]
    assert rates == [0.25, 0.5, 0.75, 1.0]


def test_cosine_decay_starts_at_the_peak_and_ends_at_the_minimum():
    total, warmup = 1000, 100
    assert learning_rate_at(warmup, total, 1.0, "cosine", warmup) == pytest.approx(1.0)
    assert learning_rate_at(total - 1, total, 1.0, "cosine", warmup, min_lr_ratio=0.1) == pytest.approx(0.1)


def test_cosine_decay_is_halfway_down_at_the_halfway_point():
    # Half a cosine wave goes through its middle value halfway along.
    total, warmup = 1001, 0
    middle = learning_rate_at(500, total, 1.0, "cosine", warmup, min_lr_ratio=0.0)
    assert middle == pytest.approx(0.5)


def test_decay_never_goes_up():
    rates = [learning_rate_at(s, 500, 1.0, "cosine", warmup_steps=50) for s in range(50, 500)]
    assert all(a >= b for a, b in zip(rates, rates[1:]))


def test_unknown_schedule_is_rejected():
    with pytest.raises(ValueError):
        learning_rate_at(0, 10, 1.0, "linear")


def make_gradients(scale):
    torch.manual_seed(0)
    layer = nn.Linear(5, 3)
    (layer(torch.randn(4, 5)).sum() * scale).backward()
    return layer


def test_gradients_longer_than_the_limit_are_shrunk_to_exactly_the_limit():
    layer = make_gradients(scale=100.0)
    before = clip_gradients(layer.parameters(), max_norm=1.0)
    after = math.sqrt(sum((p.grad**2).sum().item() for p in layer.parameters()))
    assert before > 1.0
    assert after == pytest.approx(1.0, rel=1e-4)


def test_clipping_keeps_the_direction():
    layer = make_gradients(scale=100.0)
    direction_before = torch.cat([p.grad.flatten() for p in layer.parameters()]).clone()
    clip_gradients(layer.parameters(), max_norm=1.0)
    direction_after = torch.cat([p.grad.flatten() for p in layer.parameters()])
    cosine = torch.nn.functional.cosine_similarity(direction_before, direction_after, dim=0)
    assert cosine.item() == pytest.approx(1.0)


def test_gradients_under_the_limit_are_left_alone():
    layer = make_gradients(scale=0.001)
    before = [p.grad.clone() for p in layer.parameters()]
    clip_gradients(layer.parameters(), max_norm=1.0)
    assert all(torch.equal(a, p.grad) for a, p in zip(before, layer.parameters()))


def test_same_result_as_pytorchs_clipping():
    ours = make_gradients(scale=50.0)
    theirs = make_gradients(scale=50.0)
    norm_ours = clip_gradients(ours.parameters(), max_norm=0.5)
    norm_theirs = torch.nn.utils.clip_grad_norm_(theirs.parameters(), max_norm=0.5).item()
    assert norm_ours == pytest.approx(norm_theirs, rel=1e-5)
    for a, b in zip(ours.parameters(), theirs.parameters()):
        assert torch.allclose(a.grad, b.grad, atol=1e-6)

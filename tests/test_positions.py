import math

import pytest
import torch

from pocketgpt.positions import (
    LearnedPositionEmbedding,
    SinusoidalPositionEncoding,
    make_position_encoding,
)


def test_both_kinds_return_one_vector_per_position():
    for kind in ("learned", "sinusoidal"):
        encoding = make_position_encoding(kind, context_length=16, embedding_dim=8)
        assert encoding(10).shape == (10, 8)


def test_none_means_no_encoding():
    assert make_position_encoding("none", 16, 8) is None


def test_unknown_kind_is_rejected():
    with pytest.raises(ValueError):
        make_position_encoding("rotary", 16, 8)


def test_learned_table_starts_small_and_is_trained():
    encoding = LearnedPositionEmbedding(context_length=64, embedding_dim=64)
    assert encoding(64).std().item() < 0.03
    assert all(p.requires_grad for p in encoding.parameters())


def test_sinusoid_at_position_zero_is_sin_0_and_cos_0():
    table = SinusoidalPositionEncoding(context_length=4, embedding_dim=6)(4)
    assert table[0].tolist() == [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]


def test_sinusoid_first_pair_turns_one_radian_per_step():
    table = SinusoidalPositionEncoding(context_length=4, embedding_dim=6)(4)
    for pos in range(4):
        assert table[pos, 0].item() == pytest.approx(math.sin(pos), abs=1e-6)
        assert table[pos, 1].item() == pytest.approx(math.cos(pos), abs=1e-6)


def test_sinusoid_has_nothing_to_train_and_stays_between_minus_one_and_one():
    encoding = SinusoidalPositionEncoding(context_length=512, embedding_dim=64)
    assert list(encoding.parameters()) == []
    assert encoding(512).abs().max().item() <= 1.0


def test_every_sinusoid_position_gets_a_different_vector():
    table = SinusoidalPositionEncoding(context_length=512, embedding_dim=64)(512)
    distances = torch.cdist(table, table)
    distances.fill_diagonal_(float("inf"))
    assert distances.min().item() > 0.1


def test_moving_k_steps_is_the_same_rotation_from_any_starting_position():
    # Build the rotation that moves each sine/cosine pair forward by k steps.
    # It doesn't depend on the starting position, so one matrix works for all.
    dim, k = 8, 5
    encoding = SinusoidalPositionEncoding(context_length=100, embedding_dim=dim)
    table = encoding(100)
    speeds = 10_000.0 ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    rotation = torch.zeros(dim, dim)
    for i, speed in enumerate(speeds):
        c, s = math.cos(k * speed), math.sin(k * speed)
        # (sin a, cos a) -> (sin(a+b), cos(a+b))
        rotation[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] = torch.tensor([[c, -s], [s, c]])
    for start in (0, 17, 60, 94):
        assert torch.allclose(table[start] @ rotation, table[start + k], atol=1e-5)


def test_sinusoid_similarity_depends_only_on_the_distance_between_positions():
    table = SinusoidalPositionEncoding(context_length=200, embedding_dim=64)(200)
    for k in (1, 7, 30):
        dots = (table[: 200 - k] * table[k:]).sum(dim=-1)
        assert dots.max() - dots.min() < 1e-3

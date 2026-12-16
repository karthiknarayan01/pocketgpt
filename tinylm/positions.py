"""Telling the model where each token sits.

Attention on its own can't tell order. The output at position t is a weighted
sum, and a sum doesn't care what order its terms come in. So we give every
position its own vector and add it to the token's vector before attention:

    x[t] = token_vector(token at t) + position_vector(t)

Now the same byte at two different places has two different vectors, and
queries and keys can pick up where things are, not just what they are.

There are two common ways to get the position vectors:

    learned     a (context_length, C) table, trained like the token table.
                GPT-2 does this.
    sinusoidal  fixed sine and cosine waves, nothing to train. The original
                transformer paper does this.
"""

from __future__ import annotations

import torch
from torch import nn

# Starting spread of the learned table. Small on purpose: the model starts out
# almost exactly like a model with no position information, then grows the
# position vectors as it finds them useful. A table that starts at size 1
# adds a random vector as big as the token's own vector to every position,
# which the model first has to learn to undo.
LEARNED_INIT_STD = 0.02

# Sets how slow the slowest wave is. See SinusoidalPositionEncoding.
SINUSOID_BASE = 10_000.0

POSITION_KINDS = ("none", "learned", "sinusoidal")


def make_position_encoding(kind: str, context_length: int, embedding_dim: int) -> nn.Module | None:
    """Build the position encoding named by `kind`, or return None for "none"."""
    if kind == "none":
        return None
    if kind == "learned":
        return LearnedPositionEmbedding(context_length, embedding_dim)
    if kind == "sinusoidal":
        return SinusoidalPositionEncoding(context_length, embedding_dim)
    raise ValueError(f"unknown position kind {kind!r}, expected one of {POSITION_KINDS}")


class LearnedPositionEmbedding(nn.Module):
    """A trainable table with one vector per position, from 0 to context_length - 1.

    It works exactly like the token embedding. The only difference is what
    we look up by: the position instead of the token id.
    """

    def __init__(self, context_length: int, embedding_dim: int) -> None:
        super().__init__()
        self.table = nn.Embedding(context_length, embedding_dim)
        nn.init.normal_(self.table.weight, mean=0.0, std=LEARNED_INIT_STD)

    def forward(self, time: int, start: int = 0) -> torch.Tensor:
        """Return the (time, C) vectors for positions start to start + time - 1."""
        positions = torch.arange(start, start + time, device=self.table.weight.device)
        return self.table(positions)

    def at(self, positions: torch.Tensor) -> torch.Tensor:
        """The vectors for any (B, T) tensor of position ids. (B, T, C)."""
        return self.table(positions)


class SinusoidalPositionEncoding(nn.Module):
    """Fixed position vectors made of sine and cosine waves. Nothing here is trained.

    The C numbers are split into C/2 pairs. Pair i is a clock hand that turns
    by a fixed angle every step:

        angle(pos, i) = pos / SINUSOID_BASE ** (2i / C)
        vector[pos, 2i]     = sin(angle)
        vector[pos, 2i + 1] = cos(angle)

    Each pair turns at its own speed. With C = 64, pair 0 goes all the way
    around every 6.3 positions, so it tells neighbours apart. Pair 31 needs
    about 47,000 positions to go around once, so it changes very slowly and
    tells far-apart positions apart. Together, the pairs give every position
    a different vector, and every number stays between -1 and 1.

    Using sin and cos together has a useful effect. Moving k positions
    forward turns every pair by its own fixed angle, and turning is a matrix
    multiplication that doesn't depend on where you started. So "look at the
    byte 3 positions back" is the same linear map at every position, and the
    query and key matrices can learn it once.
    """

    def __init__(self, context_length: int, embedding_dim: int) -> None:
        super().__init__()
        if embedding_dim % 2 != 0:
            raise ValueError(f"embedding_dim must be even for sine/cosine pairs, got {embedding_dim}")
        positions = torch.arange(context_length, dtype=torch.float32)[:, None]  # (T, 1)
        pair_index = torch.arange(0, embedding_dim, 2, dtype=torch.float32)  # 0, 2, 4, ... = 2i
        speeds = SINUSOID_BASE ** (-pair_index / embedding_dim)  # (C/2,) radians per step
        angles = positions * speeds  # (T, C/2)
        table = torch.zeros(context_length, embedding_dim)
        table[:, 0::2] = torch.sin(angles)
        table[:, 1::2] = torch.cos(angles)
        # A buffer, not a parameter: it moves to the GPU with the model, but
        # the optimizer never sees it.
        self.register_buffer("table", table, persistent=False)

    def forward(self, time: int, start: int = 0) -> torch.Tensor:
        """Return the (time, C) vectors for positions start to start + time - 1."""
        if start + time > len(self.table):
            raise IndexError(f"positions up to {start + time - 1} asked for, but the table has {len(self.table)}")
        return self.table[start : start + time]

    def at(self, positions: torch.Tensor) -> torch.Tensor:
        """The vectors for any (B, T) tensor of position ids. (B, T, C)."""
        return self.table[positions]

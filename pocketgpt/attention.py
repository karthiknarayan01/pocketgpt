"""One head of causal self-attention.

Every position gets to collect information from itself and from the positions
before it. It never sees positions after it.

Each position turns its vector into three smaller vectors:

    query  what this position is looking for
    key    what this position has to offer
    value  what this position passes on if someone picks it

Position t compares its query with the key of every position s <= t. A good
match gives a high score. The scores go through a softmax to become weights
that add up to 1. The output at t is the weighted average of the values.

Shapes for a batch of B sequences of T positions, each a vector of C numbers,
with a head of size H:

    x            (B, T, C)
    q, k, v      (B, T, H)       three separate linear maps of x
    scores       (B, T, T)       scores[b, t, s] = q[b, t] . k[b, s] / sqrt(H)
    weights      (B, T, T)       future masked out, then softmax over s
    output       (B, T, H)       weights @ v
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class CausalSelfAttentionHead(nn.Module):
    """A single attention head with a causal mask.

    Args:
        embedding_dim: C, the length of each input vector.
        head_size: H, the length of the query, key and value vectors.
        context_length: the most positions this head will ever see at once.
            The mask is built once at this size and cut down for shorter
            inputs.
    """

    def __init__(self, embedding_dim: int, head_size: int, context_length: int) -> None:
        super().__init__()
        self.head_size = head_size
        self.context_length = context_length
        self.query = nn.Linear(embedding_dim, head_size, bias=False)
        self.key = nn.Linear(embedding_dim, head_size, bias=False)
        self.value = nn.Linear(embedding_dim, head_size, bias=False)
        # Lower-triangular matrix of ones. Row t has ones in columns 0..t,
        # which are the positions that t is allowed to look at. A buffer is
        # saved and moved to the GPU with the model but is never trained.
        mask = torch.tril(torch.ones(context_length, context_length, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Mix each position's value with the values before it.

        Args:
            x: (B, T, C) input vectors, with T <= context_length.

        Returns:
            (B, T, H) one output vector per position.
        """
        weights = self.attention_weights(x)  # (B, T, T)
        v = self.value(x)  # (B, T, H)
        return weights @ v

    def attention_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Return the (B, T, T) weights. Row t says how much position t takes from each position.

        Three steps:

        1. Score every pair. scores[t, s] is the dot product of query t and
           key s, divided by sqrt(H). Without the division, the scores get
           bigger as H grows. With random vectors whose numbers have
           variance 1, a dot product of length H has variance H. For H = 64
           that's a spread of about 8, and softmax of numbers that far apart
           puts nearly all the weight on one position. Dividing by sqrt(H)
           brings the variance back to 1.

        2. Mask the future. Every score with s > t is set to -inf. Since
           exp(-inf) = 0, softmax gives those positions exactly zero weight,
           and the rest still add up to 1.

        3. Softmax over s, so each row is a set of weights that add up to 1.
        """
        _, time, _ = x.shape
        if time > self.context_length:
            raise ValueError(f"got {time} positions, but this head was built for at most {self.context_length}")
        q = self.query(x)  # (B, T, H)
        k = self.key(x)  # (B, T, H)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_size)  # (B, T, T)
        allowed = self.causal_mask[:time, :time]
        scores = scores.masked_fill(~allowed, float("-inf"))
        return F.softmax(scores, dim=-1)

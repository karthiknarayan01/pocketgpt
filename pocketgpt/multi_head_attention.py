"""Several attention heads side by side, each asking its own question.

One head gives each position a single weighted average of the earlier
positions. If a position wants "mostly myself" and also "the byte right
before me", one head has to blend both into one vector.

Multi-head attention runs N heads at once instead. Each head has its own
query, key and value matrices, so each can look at different positions.
Their outputs are put side by side and mixed back together:

    x                  (B, T, C)
      split into N heads of size H = C / N
    head 1 output      (B, T, H)
    head 2 output      (B, T, H)
    ...
    head N output      (B, T, H)
      put side by side
    concatenated       (B, T, N*H) = (B, T, C)
      output projection (C x C)
    output             (B, T, C)

Splitting C into N smaller heads keeps the cost about the same as one big
head. The total size of all the queries, keys and values is still C.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from pocketgpt.kv_cache import LayerCache


class MultiHeadCausalSelfAttention(nn.Module):
    """N causal self-attention heads computed together, then mixed by an output projection.

    This gives the same result as N separate CausalSelfAttentionHead modules
    whose outputs are concatenated and passed through `output`. It just
    does all N heads with one set of matrix multiplications.

    Args:
        embedding_dim: C, the length of each input vector. Must divide evenly
            by num_heads.
        num_heads: N, how many heads.
        context_length: the most positions this layer will ever see at once.
        dropout: during training, the fraction of attention weights, and of
            the layer's output numbers, that are randomly set to zero. 0
            turns it off. It does nothing in eval mode.
    """

    def __init__(self, embedding_dim: int, num_heads: int, context_length: int, dropout: float = 0.0) -> None:
        super().__init__()
        if embedding_dim % num_heads != 0:
            raise ValueError(f"embedding_dim {embedding_dim} doesn't divide into {num_heads} heads")
        self.num_heads = num_heads
        self.head_size = embedding_dim // num_heads
        self.context_length = context_length
        # One (C x C) matrix each for queries, keys and values. Its first H
        # output columns are head 1's matrix, the next H are head 2's, and so
        # on. That's the same as N separate (C x H) matrices stored together.
        self.query = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.key = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.value = nn.Linear(embedding_dim, embedding_dim, bias=False)
        # Mixes the heads' outputs. Without it, the first H numbers of the
        # output could only ever come from head 1, the next H from head 2,
        # and so on. This lets every output number draw on every head.
        self.output = nn.Linear(embedding_dim, embedding_dim, bias=False)
        # Two separate dropouts, like GPT-2. One drops some of the attention
        # weights, so a position can't rely on always seeing one particular
        # earlier position. The other drops some of what the layer adds to x.
        self.weight_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)
        mask = torch.tril(torch.ones(context_length, context_length, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x: torch.Tensor, cache: LayerCache | None = None) -> torch.Tensor:
        """Run all heads and mix their outputs.

        Args:
            x: (B, T, C) input vectors, with T <= context_length.
            cache: optional keys and values of earlier positions. With it, x
                holds only the new positions. Their keys and values are
                added to the cache, and their queries look at everything in
                it. See pocketgpt/kv_cache.py.

        Returns:
            (B, T, C) one output vector per position of x.
        """
        batch, time, channels = x.shape
        q = self._split_heads(self.query(x))  # (B, N, T, H)
        k = self._split_heads(self.key(x))  # (B, N, T, H)
        v = self._split_heads(self.value(x))  # (B, N, T, H)
        if cache is not None:
            k, v = cache.append(k, v)  # (B, N, S, H), with S = earlier positions + T
        padding = None if cache is None else cache.padding[:, : k.shape[2]]
        weights = self.weight_dropout(self._weights(q, k, padding))  # (B, N, T, S)
        per_head = weights @ v  # (B, N, T, H)
        # Put the heads back side by side: (B, N, T, H) -> (B, T, N, H) -> (B, T, C).
        # transpose only changes how the numbers are read, not where they sit
        # in memory. contiguous() copies them into the new order so view()
        # can merge the last two axes.
        joined = per_head.transpose(1, 2).contiguous().view(batch, time, channels)
        return self.output_dropout(self.output(joined))

    def attention_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Return the (B, N, T, T) weights: one T x T grid per head.

        Same three steps as one head: score with q . k / sqrt(H), mask the
        future with -inf, softmax each row. The head axis just rides along
        as an extra batch axis, so every head gets its own grid from the same
        matrix multiplication.
        """
        return self._weights(self._split_heads(self.query(x)), self._split_heads(self.key(x)))

    def _weights(self, q: torch.Tensor, k: torch.Tensor, padding: torch.Tensor | None = None) -> torch.Tensor:
        """Attention weights for T queries over S keys. (B, N, T, H) and (B, N, S, H) -> (B, N, T, S).

        Without a cache, S = T. With one, the T queries are the last T of
        the S positions. So query i sits at position S - T + i, and it may
        look at keys 0 to S - T + i. Those are rows S - T to S - 1 of the
        full causal mask, cut to its first S columns.

        `padding` is an optional (B, S) mask of padded slots. No query looks
        at a padded key, except a padded query at itself. Without that one
        exception, a padded query would have nothing at all to look at, and
        softmax of all -inf is NaN. Its output is thrown away anyway, but a
        NaN value would leak into real rows through 0 x NaN = NaN.
        """
        time, total = q.shape[2], k.shape[2]
        if total > self.context_length:
            raise ValueError(f"got {total} positions, but this layer was built for at most {self.context_length}")
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_size)  # (B, N, T, S)
        allowed = self.causal_mask[total - time : total, :total]  # (T, S)
        if padding is not None:
            query_slots = torch.arange(total - time, total, device=q.device)[:, None]  # (T, 1)
            is_self = query_slots == torch.arange(total, device=q.device)[None, :]  # (T, S)
            allowed = allowed & (~padding[:, None, None, :] | is_self)  # (B, 1, T, S)
        scores = scores.masked_fill(~allowed, float("-inf"))
        return F.softmax(scores, dim=-1)

    def _split_heads(self, projected: torch.Tensor) -> torch.Tensor:
        """Turn (B, T, C) into (B, N, T, H).

        view() cuts the last axis into N groups of H numbers, one per head.
        transpose() moves the head axis next to the batch axis, so the
        matrix multiplications above treat each head like a separate batch.
        """
        batch, time, _ = projected.shape
        return projected.view(batch, time, self.num_heads, self.head_size).transpose(1, 2)

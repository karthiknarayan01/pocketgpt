"""One transformer block: attention, then a feed-forward layer, each with a residual add and a layer norm.

With norm="pre" (GPT-2):

    x = x + attention(norm1(x))
    x = x + feed_forward(norm2(x))

With norm="post" (the original transformer):

    x = norm1(x + attention(x))
    x = norm2(x + feed_forward(x))

A block takes a (B, T, C) tensor and returns one of the same shape. That's
what lets blocks be stacked: the output of one is a valid input for the next.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn

from pocketgpt.feed_forward import FeedForward
from pocketgpt.kv_cache import LayerCache
from pocketgpt.layer_norm import NORM_PLACEMENTS, LayerNorm
from pocketgpt.multi_head_attention import MultiHeadCausalSelfAttention


class TransformerBlock(nn.Module):
    """Multi-head causal self-attention and a feed-forward layer, with residuals and layer norms.

    Args:
        embedding_dim: C.
        num_heads: N, attention heads. Must divide C.
        context_length: the most positions the block will ever see at once.
        feed_forward: the feed-forward layer's activation: "gelu", "relu" or
            "linear". None leaves the layer out.
        residual: if True, each layer adds its output to x. If False, each
            layer replaces x with its output.
        norm: "pre", "post" or "none".
        dropout: the dropout fraction used inside attention and the
            feed-forward layer. 0 turns it off.
    """

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        context_length: int,
        feed_forward: str | None = "gelu",
        residual: bool = True,
        norm: str = "pre",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if norm not in NORM_PLACEMENTS:
            raise ValueError(f"unknown norm placement {norm!r}, expected one of {NORM_PLACEMENTS}")
        self.residual = residual
        self.norm = norm
        use_norm = norm != "none"
        self.attention = MultiHeadCausalSelfAttention(embedding_dim, num_heads, context_length, dropout)
        self.attention_norm = LayerNorm(embedding_dim) if use_norm else None
        self.feed_forward = (
            None if feed_forward is None else FeedForward(embedding_dim, activation=feed_forward, dropout=dropout)
        )
        self.feed_forward_norm = LayerNorm(embedding_dim) if use_norm and feed_forward is not None else None

    def forward(self, x: torch.Tensor, cache: LayerCache | None = None) -> torch.Tensor:
        """Run attention, then the feed-forward layer. (B, T, C) in, (B, T, C) out.

        `cache` holds this block's keys and values of earlier positions.
        Only attention uses it. Everything else in the block works on one
        position at a time, so it never needs to see earlier positions.
        """
        x = self._run_layer(lambda h: self.attention(h, cache), self.attention_norm, x)
        if self.feed_forward is not None:
            x = self._run_layer(self.feed_forward, self.feed_forward_norm, x)
        return x

    def _run_layer(
        self, layer: Callable[[torch.Tensor], torch.Tensor], norm: LayerNorm | None, x: torch.Tensor
    ) -> torch.Tensor:
        """Run one layer with its residual connection and layer norm.

        With the residual, x keeps everything it had and the layer only has
        to add what's new. The gradient also gets a direct path back: the
        derivative of x + layer(x) with respect to x is 1 + layer'(x), so
        even when layer'(x) is tiny, the 1 still carries the gradient
        through.

        Pre-norm normalizes only the layer's input. x itself, and the direct
        path through the "x +", stay untouched. Post-norm normalizes the sum,
        so the norm sits on that direct path too.
        """
        layer_input = norm(x) if self.norm == "pre" else x
        out = layer(layer_input)
        x = x + out if self.residual else out
        if self.norm == "post":
            x = norm(x)
        return x

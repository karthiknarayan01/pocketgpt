"""A language model where each position can look back at earlier tokens through multi-head attention.

    token_ids   (B, T)
        |  token_embedding: look up a row of the (V, C) matrix E
        |  plus position_encoding: a (T, C) vector per position (optional)
        v
    x           (B, T, C)
        |  x = x + attention(x)       N heads, then the output projection
        v
    x           (B, T, C)     position t now also carries information from 0..t
        |  x = x + feed_forward(x)    on each position separately (optional)
        v
    x           (B, T, C)
        |  unembedding: multiply by the (C, V) matrix W
        v
    logits      (B, T, V)

Attention is the only place where positions talk to each other. The
feed-forward layer then works on what each position collected.

The "x +" parts are residual connections. Each layer adds what it found to x
instead of replacing x, so the token's own vector is never lost.

Layer norm keeps x at a steady size. With norm="pre" (GPT-2), each layer
reads a normalized copy of x and the final x is normalized before the
unembedding:

    x = x + attention(norm1(x))
    x = x + feed_forward(norm2(x))
    logits = unembedding(final_norm(x))

With norm="post" (the original transformer), x itself is normalized after
each add:

    x = norm1(x + attention(x))
    x = norm2(x + feed_forward(x))
"""

from __future__ import annotations

import math

import torch
from torch import nn

from tinylm.feed_forward import FeedForward
from tinylm.layer_norm import NORM_PLACEMENTS, LayerNorm
from tinylm.loss import next_token_loss
from tinylm.multi_head_attention import MultiHeadCausalSelfAttention
from tinylm.positions import make_position_encoding

# Starting spread of the output layer. Small, so the first scores are close
# to zero, the first guess is uniform, and the loss starts at ln(V).
OUTPUT_INIT_STD = 0.02


class AttentionLanguageModel(nn.Module):
    """Token and position embeddings, multi-head causal self-attention, a feed-forward layer, then vocabulary scores.

    Args:
        vocab_size: V, the number of different token ids.
        embedding_dim: C, the length of each token's vector.
        num_heads: N, how many attention heads. Each head gets C / N numbers.
            With N = 1 there is one head of size C.
        context_length: the most tokens the model looks at for one prediction.
        position: how positions are encoded. "none" (attention sees a bag of
            tokens), "learned" (a trained table, like GPT-2) or "sinusoidal"
            (fixed sine and cosine waves, like the original transformer).
        feed_forward: the feed-forward layer's activation: "gelu", "relu" or
            "linear" (no activation). None leaves the layer out entirely.
        residual: if True, attention and the feed-forward layer add their
            output to x. If False, each one replaces x with its output.
        norm: where layer norm goes. "pre" (before each layer, plus one at
            the end, like GPT-2), "post" (after each add, like the original
            transformer) or "none".
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        num_heads: int,
        context_length: int,
        position: str = "learned",
        feed_forward: str | None = "gelu",
        residual: bool = True,
        norm: str = "pre",
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.context_length = context_length
        if norm not in NORM_PLACEMENTS:
            raise ValueError(f"unknown norm placement {norm!r}, expected one of {NORM_PLACEMENTS}")
        self.residual = residual
        self.norm = norm
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.position_encoding = make_position_encoding(position, context_length, embedding_dim)
        self.attention = MultiHeadCausalSelfAttention(embedding_dim, num_heads, context_length)
        self.feed_forward = None if feed_forward is None else FeedForward(embedding_dim, activation=feed_forward)
        use_norm = norm != "none"
        self.attention_norm = LayerNorm(embedding_dim) if use_norm else None
        self.feed_forward_norm = LayerNorm(embedding_dim) if use_norm and feed_forward is not None else None
        self.final_norm = LayerNorm(embedding_dim) if norm == "pre" else None
        self.unembedding = nn.Linear(embedding_dim, vocab_size, bias=False)
        self._init_weights()

    def forward(
        self, token_ids: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute next-token scores. If targets are given, also compute the average loss.

        Args:
            token_ids: (B, T) int64 input ids, with T <= context_length.
            targets: optional (B, T) int64 ids of the real next tokens.

        Returns:
            logits: (B, T, V) raw scores for the next token.
            loss: the average cross-entropy over all B*T positions, or None.
        """
        x = self.token_embedding(token_ids)  # (B, T, C)
        if self.position_encoding is not None:
            # (T, C) is added to every sequence in the batch.
            x = x + self.position_encoding(token_ids.shape[1])
        x = self._run_layer(self.attention, self.attention_norm, x)  # (B, T, C)
        if self.feed_forward is not None:
            x = self._run_layer(self.feed_forward, self.feed_forward_norm, x)  # (B, T, C)
        if self.final_norm is not None:
            x = self.final_norm(x)
        logits = self.unembedding(x)  # (B, T, V)
        if targets is None:
            return logits, None
        return logits, next_token_loss(logits, targets)

    def _run_layer(self, layer: nn.Module, norm: LayerNorm | None, x: torch.Tensor) -> torch.Tensor:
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

    def _init_weights(self) -> None:
        """Start the attention head with queries, keys and values of size about 1.

        The bigram model drew every weight from N(0, 0.02^2). That doesn't
        work here. A score is (x Wq) . (x Wk), so it multiplies two small
        embeddings and two small weight matrices together. With 0.02
        everywhere, every score starts around 0.00001. Softmax of nearly
        equal scores is a flat average. And the gradient that would make
        the scores differ has to pass through the other tiny matrix: the
        gradient for Wq is scaled by Wk and the other way round. So the head
        starts at a flat spot and can stay stuck there.

        Instead:
          - E from N(0, 1), so each embedding number has variance 1.
          - Wq, Wk, Wv from N(0, 1/C). A sum of C products of variance-1
            numbers and variance-1/C weights has variance 1. So q, k and v
            start with numbers of size about 1, and after the sqrt(H)
            division the scores do too. Different positions get clearly
            different weights from the first step.
          - The output projection from N(0, 1/C) too, for the same reason:
            it keeps the attention output at about the size of its input.
          - W (the output layer) from N(0, OUTPUT_INIT_STD^2), so the
            starting logits are still close to zero and the loss still
            starts at ln(V).

        A learned position table and the feed-forward layer set their own
        starting weights. See LearnedPositionEmbedding and FeedForward.
        """
        embedding_dim = self.token_embedding.embedding_dim
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=1.0)
        attention = self.attention
        for projection in (attention.query, attention.key, attention.value, attention.output):
            nn.init.normal_(projection.weight, mean=0.0, std=1.0 / math.sqrt(embedding_dim))
        nn.init.normal_(self.unembedding.weight, mean=0.0, std=OUTPUT_INIT_STD)

"""A language model where each position can look back at earlier tokens through one attention head.

    token_ids   (B, T)
        |  token_embedding: look up a row of the (V, C) matrix E
        |  plus position_encoding: a (T, C) vector per position (optional)
        v
    x           (B, T, C)
        |  one causal self-attention head
        v
    h           (B, T, H)     position t now carries information from 0..t
        |  unembedding: multiply by the (H, V) matrix W
        v
    logits      (B, T, V)

This is the bigram model with an attention head in the middle. The head is the
only place where positions talk to each other.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from tinylm.attention import CausalSelfAttentionHead
from tinylm.loss import next_token_loss
from tinylm.positions import make_position_encoding

# Starting spread of the output layer. Small, so the first scores are close
# to zero, the first guess is uniform, and the loss starts at ln(V).
OUTPUT_INIT_STD = 0.02


class AttentionLanguageModel(nn.Module):
    """Token embedding, one causal self-attention head, then a linear map to vocabulary scores.

    Args:
        vocab_size: V, the number of different token ids.
        embedding_dim: C, the length of each token's vector.
        head_size: H, the length of the attention head's output.
        context_length: the most tokens the model looks at for one prediction.
        position: how positions are encoded. "none" (attention sees a bag of
            tokens), "learned" (a trained table, like GPT-2) or "sinusoidal"
            (fixed sine and cosine waves, like the original transformer).
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        head_size: int,
        context_length: int,
        position: str = "learned",
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.position_encoding = make_position_encoding(position, context_length, embedding_dim)
        self.attention = CausalSelfAttentionHead(embedding_dim, head_size, context_length)
        self.unembedding = nn.Linear(head_size, vocab_size, bias=False)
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
        h = self.attention(x)  # (B, T, H)
        logits = self.unembedding(h)  # (B, T, V)
        if targets is None:
            return logits, None
        return logits, next_token_loss(logits, targets)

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
          - W (the output layer) from N(0, OUTPUT_INIT_STD^2), so the
            starting logits are still close to zero and the loss still
            starts at ln(V).

        A learned position table sets its own starting weights. See
        LearnedPositionEmbedding.
        """
        embedding_dim = self.token_embedding.embedding_dim
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=1.0)
        for projection in (self.attention.query, self.attention.key, self.attention.value):
            nn.init.normal_(projection.weight, mean=0.0, std=1.0 / math.sqrt(embedding_dim))
        nn.init.normal_(self.unembedding.weight, mean=0.0, std=OUTPUT_INIT_STD)

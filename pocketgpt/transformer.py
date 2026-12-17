"""A decoder-only transformer: embeddings, a stack of transformer blocks, then vocabulary scores.

    token_ids   (B, T)
        |  token_embedding: look up a row of the (V, C) matrix E
        |  plus position_encoding: a (T, C) vector per position (optional)
        v
    x           (B, T, C)
        |  block 1:  attention, then feed-forward, each with a residual add and a norm
        |  block 2
        |  ...
        |  block L
        v
    x           (B, T, C)
        |  final_norm (pre-norm only)
        |  unembedding: multiply by the (C, V) matrix W
        v
    logits      (B, T, V)

Every block reads x and writes an update back into it. Block 1 can only look
at what earlier positions are: their byte and their position. Block 2 sees x
after block 1 has written into it, so it can look at what earlier positions
found out in block 1, and so on up the stack.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from pocketgpt.block import TransformerBlock
from pocketgpt.kv_cache import KVCache, LayerCache
from pocketgpt.layer_norm import LayerNorm
from pocketgpt.loss import next_token_loss
from pocketgpt.positions import make_position_encoding

# Starting spread of the output layer. Small, so the first scores are close
# to zero, the first guess is uniform, and the loss starts at ln(V).
OUTPUT_INIT_STD = 0.02


class TransformerLanguageModel(nn.Module):
    """Token and position embeddings, L transformer blocks, then a linear map to vocabulary scores.

    Args:
        vocab_size: V, the number of different token ids.
        embedding_dim: C, the length of each token's vector.
        num_heads: N, attention heads per block. Each head gets C / N numbers.
        context_length: the most tokens the model looks at for one prediction.
        num_layers: L, how many blocks are stacked.
        position: "none", "learned" (a trained table, like GPT-2) or
            "sinusoidal" (fixed sine and cosine waves, like the original
            transformer).
        feed_forward: the feed-forward layer's activation in every block:
            "gelu", "relu" or "linear". None leaves it out.
        residual: if True, every layer adds its output to x. If False, every
            layer replaces x.
        norm: "pre" (GPT-2), "post" (the original transformer) or "none".
            Pre-norm also adds one final norm before the unembedding.
        dropout: during training, the fraction of numbers randomly set to
            zero after the embeddings, on the attention weights, and on what
            each layer adds to x. 0 turns it off. model.eval() turns it off
            too, so scoring and generation always use the full model.
        tie_embeddings: if True, the output layer reuses the token embedding
            matrix E instead of having its own. See _init_weights.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        num_heads: int,
        context_length: int,
        num_layers: int = 1,
        position: str = "learned",
        feed_forward: str | None = "gelu",
        residual: bool = True,
        norm: str = "pre",
        dropout: float = 0.0,
        tie_embeddings: bool = False,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.position_encoding = make_position_encoding(position, context_length, embedding_dim)
        self.embedding_dropout = nn.Dropout(dropout)
        # nn.ModuleList registers every block as a submodule, so their weights
        # show up in model.parameters(). A plain Python list would hide them.
        self.blocks = nn.ModuleList(
            TransformerBlock(embedding_dim, num_heads, context_length, feed_forward, residual, norm, dropout)
            for _ in range(num_layers)
        )
        self.final_norm = LayerNorm(embedding_dim) if norm == "pre" else None
        self.unembedding = nn.Linear(embedding_dim, vocab_size, bias=False)
        self.tie_embeddings = tie_embeddings
        # See _init_weights.
        self.embedding_init_std = OUTPUT_INIT_STD if tie_embeddings else 1.0
        if tie_embeddings:
            # Both are (V, C) matrices. After this they are the same tensor,
            # so a gradient from either use updates the one shared copy.
            self.unembedding.weight = self.token_embedding.weight
        self._init_weights()

    def forward(
        self, token_ids: torch.Tensor, targets: torch.Tensor | None = None, cache: KVCache | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute next-token scores. If targets are given, also compute the average loss.

        Args:
            token_ids: (B, T) int64 input ids, with T <= context_length.
            targets: optional (B, T) int64 ids of the real next tokens.
            cache: optional keys and values of earlier positions, from
                new_cache. Then token_ids are only the new positions. See
                pocketgpt/kv_cache.py.

        Returns:
            logits: (B, T, V) raw scores for the next token.
            loss: the average cross-entropy over all B*T positions, or None.
        """
        logits = self.unembedding(self.hidden_states(token_ids, cache=cache))  # (B, T, V)
        if targets is None:
            return logits, None
        return logits, next_token_loss(logits, targets)

    def hidden_states(
        self,
        token_ids: torch.Tensor,
        extra_input: torch.Tensor | None = None,
        cache: KVCache | None = None,
        padding: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Everything up to the unembedding: (B, T) ids -> (B, T, C) vectors.

        `extra_input` is an optional (B, T, C) tensor added to the token
        embeddings. CoBPE uses it for the modifier embeddings.

        With a cache, the T tokens go in the slots right after the
        cache.length it already holds, and every block adds their keys and
        values to its part of the cache. `padding` is an optional (B, T)
        mask of padded tokens, for rows padded on the left. Each row's
        position vectors count only its real tokens. See pocketgpt/kv_cache.py.
        """
        x = self.token_embedding(token_ids)  # (B, T, C)
        if extra_input is not None:
            x = x + extra_input
        if cache is not None:
            batch, time = token_ids.shape[:2]
            if padding is None:
                padding = torch.zeros(batch, time, dtype=torch.bool, device=token_ids.device)
            cache.mark_padding(padding)
            if self.position_encoding is not None:
                x = x + self.position_encoding.at(cache.positions(time))  # (B, T, C)
        elif self.position_encoding is not None:
            # (T, C) is added to every sequence in the batch.
            x = x + self.position_encoding(token_ids.shape[1])
        x = self.embedding_dropout(x)
        for i, block in enumerate(self.blocks):
            x = block(x, None if cache is None else cache.layers[i])  # (B, T, C)
        if self.final_norm is not None:
            x = self.final_norm(x)
        return x

    def new_cache(self, batch_size: int) -> KVCache:
        """An empty KV cache for `batch_size` sequences, with room for context_length positions."""
        weight = self.token_embedding.weight
        layers = [
            LayerCache(
                batch_size,
                block.attention.num_heads,
                self.context_length,
                block.attention.head_size,
                weight.device,
                weight.dtype,
            )
            for block in self.blocks
        ]
        return KVCache(layers)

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

        The same rule applies in every block. A learned position table, the
        feed-forward layers and the layer norms set their own starting
        weights. See LearnedPositionEmbedding, FeedForward and LayerNorm.

        Tied embeddings are one matrix doing both jobs, so it can't start at
        size 1 for the input and 0.02 for the output. It starts at 0.02,
        like GPT-2, so the first guess is still uniform. That's fine for the
        input side only with pre-norm: each block normalizes x before
        attention reads it, so small embeddings no longer make every score
        near zero.

        With a BPE vocabulary of 8,192 and C = 384, E alone is 3.1M weights.
        Tying saves another 3.1M that a separate output layer would cost.
        """
        embedding_dim = self.token_embedding.embedding_dim
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=self.embedding_init_std)
        for block in self.blocks:
            attention = block.attention
            for projection in (attention.query, attention.key, attention.value, attention.output):
                nn.init.normal_(projection.weight, mean=0.0, std=1.0 / math.sqrt(embedding_dim))
        if not self.tie_embeddings:
            nn.init.normal_(self.unembedding.weight, mean=0.0, std=OUTPUT_INIT_STD)

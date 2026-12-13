"""The smallest trainable language model: predict the next token from the current one.

Data flow for a batch of B sequences of T token ids:

    token_ids   (B, T)        integers in [0, V)
        |  token_embedding: row lookup in a (V, d) matrix E
        v
    hidden      (B, T, d)     one d-dimensional vector per position
        |  unembedding: multiply by a (d, V) matrix W
        v
    logits      (B, T, V)     one score per possible next token
        |  softmax (inside cross_entropy)
        v
    probabilities over the next token, compared against the true next token

Each position is handled on its own: the logits at position t are computed
from token t alone. That is what makes this a *bigram* model (it models pairs
"current token -> next token"), and it is also its main limitation.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

# Standard deviation for the initial weights. GPT-2 uses the same value.
# Small weights make the starting logits close to zero, so the first
# prediction is close to uniform over the vocabulary (see _init_weights).
INIT_STD = 0.02


class BigramLanguageModel(nn.Module):
    """Embedding lookup followed by a linear map back to vocabulary scores.

    Args:
        vocab_size: V, the number of distinct token ids.
        embedding_dim: d, the length of each token's vector.

    The pair (E, W) together defines a V x V table of logits, E @ W, where
    row i holds the scores for "what follows token i". When d < V that table
    is forced to have rank at most d, so the model has to find a compressed
    description of which tokens behave alike instead of memorising each pair
    independently.
    """

    def __init__(self, vocab_size: int, embedding_dim: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        # E: row i is the vector for token i. Looking up row i is the same as
        # multiplying a one-hot vector for i by E, done without building the
        # one-hot vector.
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        # W: maps a d-dimensional vector to V scores. No bias, matching the
        # output layer of GPT-style models.
        self.unembedding = nn.Linear(embedding_dim, vocab_size, bias=False)
        self._init_weights()

    def forward(
        self, token_ids: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute next-token logits and, if targets are given, the mean loss.

        Args:
            token_ids: (B, T) int64 input ids.
            targets: optional (B, T) int64 ids of the true next tokens.

        Returns:
            logits: (B, T, V) unnormalised scores for the next token.
            loss: scalar mean cross-entropy over all B*T positions, or None.
        """
        hidden = self.token_embedding(token_ids)  # (B, T, d)
        logits = self.unembedding(hidden)  # (B, T, V)
        if targets is None:
            return logits, None
        loss = next_token_loss(logits, targets)
        return logits, loss

    def _init_weights(self) -> None:
        """Draw every weight from N(0, INIT_STD^2).

        PyTorch's defaults would draw E from N(0, 1) and W from
        U(-1/sqrt(d), 1/sqrt(d)). A logit is a sum of d products e_k * w_k,
        so its variance is d * Var(e) * Var(w) = d * 1 * 1/(3d) = 1/3, i.e.
        starting logits of size ~0.6. With N(0, 0.02^2) for both, the
        variance is d * 0.02^4, which for d = 64 is about 1e-5: the logits
        start essentially at zero and the first prediction is uniform. That
        gives a known starting loss, ln(V), to check training against.
        """
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=INIT_STD)
        nn.init.normal_(self.unembedding.weight, mean=0.0, std=INIT_STD)


def next_token_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy between predicted next-token scores and true next tokens.

    For one position with logits z and true next token y:

        p_j  = exp(z_j) / sum_k exp(z_k)      (softmax)
        loss = -log p_y

    The loss is 0 when the model gives the true token probability 1, and grows
    without bound as that probability goes to 0. Its gradient with respect to
    the logits is simply p - onehot(y): every wrong token's score is pushed
    down in proportion to the probability the model gave it, and the true
    token's score is pushed up by (1 - p_y).

    `F.cross_entropy` takes raw logits (it applies log-softmax internally in a
    numerically stable way) and expects a 2-D (N, V) input, so the B and T
    axes are flattened into one axis of B*T independent examples.
    """
    batch, time, vocab = logits.shape
    return F.cross_entropy(logits.reshape(batch * time, vocab), targets.reshape(batch * time))

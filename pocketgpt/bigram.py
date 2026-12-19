"""The smallest language model we can train: guess the next token from the current one.

Here is what happens to a batch of B sequences, each T tokens long:

    token_ids   (B, T)        integers from 0 to V-1
        |  token_embedding: look up a row of the (V, d) matrix E
        v
    hidden      (B, T, d)     one vector of d numbers per position
        |  unembedding: multiply by the (d, V) matrix W
        v
    logits      (B, T, V)     one score for every possible next token
        |  softmax (done inside cross_entropy)
        v
    probabilities for the next token, checked against the real next token

Each position is handled on its own. The scores at position t come from
token t and nothing else. That's why it's called a bigram model. It only
looks at pairs: the current token and the next one. It's also the biggest
weakness of this model.
"""

from __future__ import annotations

import torch
from torch import nn

from pocketgpt.loss import next_token_loss

# How spread out the starting weights are. GPT-2 uses the same number.
# Small weights mean all the first scores are close to zero, so the model's
# first guess gives every token about the same probability.
INIT_STD = 0.02


class BigramLanguageModel(nn.Module):
    """Look up a vector for the token, then turn that vector into a score for every possible next token.

    Args:
        vocab_size: V, the number of different token ids.
        embedding_dim: d, how many numbers are in each token's vector.

    If you multiply E and W you get a V x V table. Row i holds the scores
    for whatever comes after token i. So the model really is a table of pair
    scores. It just stores that table as two smaller matrices.

    When d is smaller than V, that table can't be anything you like. Its
    rank is at most d. So the model can't memorise every pair separately.
    It has to notice which tokens behave alike and give them similar vectors.
    """

    def __init__(self, vocab_size: int, embedding_dim: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        # E: row i is the vector for token i. Looking up row i gives the
        # same answer as multiplying a one-hot vector for i by E. We just
        # skip building the one-hot vector.
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        # W: turns a vector of d numbers into V scores. GPT-style models
        # leave out the bias here, so we do too.
        self.unembedding = nn.Linear(embedding_dim, vocab_size, bias=False)
        self._init_weights()

    def forward(
        self, token_ids: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute the next-token scores. If targets are given, also compute the average loss.

        Args:
            token_ids: (B, T) int64 input ids.
            targets: optional (B, T) int64 ids of the real next tokens.

        Returns:
            logits: (B, T, V) raw scores for the next token, before softmax.
            loss: the average cross-entropy over all B*T positions, or None
                when no targets were given.
        """
        hidden = self.token_embedding(token_ids)  # (B, T, d)
        logits = self.unembedding(hidden)  # (B, T, V)
        if targets is None:
            return logits, None
        loss = next_token_loss(logits, targets)
        return logits, loss

    def _init_weights(self) -> None:
        """Draw every starting weight from a normal distribution with spread INIT_STD.

        Why not keep PyTorch's defaults? By default E comes from N(0, 1) and
        W is uniform between -1/sqrt(d) and 1/sqrt(d). A score is a sum of d
        products e_k * w_k. Its variance is d * Var(e) * Var(w), which works
        out to d * 1 * 1/(3d) = 1/3. So the starting scores are around 0.6
        in size, and they're all different.

        With 0.02 for both, the variance is d * 0.02^4. For d = 64 that's
        about 0.00001. The scores start at basically zero and the first guess
        is uniform. That gives us a known starting loss, ln(V), to check
        against.
        """
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=INIT_STD)
        nn.init.normal_(self.unembedding.weight, mean=0.0, std=INIT_STD)


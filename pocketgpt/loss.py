"""The loss every next-token model in this package is trained on."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def next_token_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Average cross-entropy between the predicted scores and the real next tokens.

    Take one position. Call its scores z and the real next token y.

        p_j  = exp(z_j) / sum_k exp(z_k)      (softmax)
        loss = -log p_y

    If the model gives the real token probability 1, the loss is 0. As that
    probability drops toward 0, the loss grows without limit.

    The gradient of this loss with respect to the scores is just
    p - onehot(y). Each wrong token's score gets pushed down by the
    probability the model gave it. The real token's score gets pushed up by
    1 - p_y.

    `F.cross_entropy` takes raw scores and does the softmax itself, in a way
    that doesn't overflow. It wants a 2-D input of shape (N, V), so we merge
    the B and T axes into one list of B*T separate examples.
    """
    batch, time, vocab = logits.shape
    return F.cross_entropy(logits.reshape(batch * time, vocab), targets.reshape(batch * time))

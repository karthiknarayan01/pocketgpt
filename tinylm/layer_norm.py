"""Layer normalization: rescale each position's vector to average 0 and variance 1.

Every layer in the model was set up assuming its input numbers have size
about 1. The residual adds make x grow, so that stops being true. Layer norm
puts it back, one position at a time:

    for each position's vector of C numbers:
        mean     = average of the C numbers
        variance = average of (number - mean)^2
        normed   = (number - mean) / sqrt(variance + eps)
        out      = gain * normed + bias          (gain and bias are learned)

Each position is normalized on its own, using only its own C numbers. Nothing
depends on the other positions or the other sequences in the batch.
"""

from __future__ import annotations

import torch
from torch import nn

NORM_PLACEMENTS = ("none", "pre", "post")


class LayerNorm(nn.Module):
    """Normalize the last axis to average 0 and variance 1, then apply a learned gain and bias.

    This does the same thing as torch.nn.LayerNorm. It's written out so the
    steps are visible.

    Args:
        embedding_dim: C, the length of the vectors being normalized.
        eps: a small number added to the variance before the square root, so
            a vector whose numbers are all the same doesn't divide by zero.
    """

    def __init__(self, embedding_dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        # The gain starts at 1 and the bias at 0, so at the start the layer
        # only normalizes. Training can then pick a different size and
        # center for each of the C numbers if that helps.
        self.gain = nn.Parameter(torch.ones(embedding_dim))
        self.bias = nn.Parameter(torch.zeros(embedding_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize every position's vector.

        Args:
            x: (..., C). Usually (B, T, C).

        Returns:
            (..., C), the same shape.
        """
        mean = x.mean(dim=-1, keepdim=True)  # (B, T, 1)
        # unbiased=False divides by C, not C - 1. We want the variance of
        # these exact C numbers, not an estimate for a larger population.
        variance = x.var(dim=-1, keepdim=True, unbiased=False)  # (B, T, 1)
        normed = (x - mean) / torch.sqrt(variance + self.eps)  # (B, T, C)
        return self.gain * normed + self.bias

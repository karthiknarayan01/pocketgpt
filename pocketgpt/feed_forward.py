"""The feed-forward layer: a small two-layer network applied to each position on its own.

Attention moves information between positions. After it, each position holds
a vector that mixes what it collected. The feed-forward layer then works on
that vector, one position at a time, with no communication between positions:

    h        (B, T, C)
      first linear layer: C -> 4C, plus a bias
    a        (B, T, 4C)
      activation (GELU or ReLU), applied to each number separately
    a        (B, T, 4C)
      second linear layer: 4C -> C, plus a bias
    out      (B, T, C)

The activation in the middle is the whole point. Without it, the two linear
layers multiply out to a single (C x C) matrix, and the layer could only do
what one matrix does. With it, the layer can react to combinations, like
"this byte AND that byte", which no single matrix can.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

ACTIVATIONS = ("gelu", "relu", "linear")


class FeedForward(nn.Module):
    """Linear, activation, linear. The same weights are used at every position.

    Args:
        embedding_dim: C, the length of each input and output vector.
        hidden_multiplier: the middle layer has hidden_multiplier * C
            numbers. The original transformer and GPT-2 both use 4.
        activation: "gelu" (GPT-2), "relu" (the original transformer), or
            "linear". "linear" leaves out the activation, so the two linear
            layers collapse into one linear map. It's there to measure what
            the activation adds, with the exact same number of weights.
        dropout: during training, the fraction of output numbers randomly
            set to zero. 0 turns it off. It does nothing in eval mode.
    """

    def __init__(
        self, embedding_dim: int, hidden_multiplier: int = 4, activation: str = "gelu", dropout: float = 0.0
    ) -> None:
        super().__init__()
        if activation not in ACTIVATIONS:
            raise ValueError(f"unknown activation {activation!r}, expected one of {ACTIVATIONS}")
        hidden_dim = hidden_multiplier * embedding_dim
        self.activation = activation
        self.expand = nn.Linear(embedding_dim, hidden_dim)
        self.contract = nn.Linear(hidden_dim, embedding_dim)
        self.dropout = nn.Dropout(dropout)
        self._init_weights()

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Apply the network to every position.

        Args:
            h: (..., C). Any leading axes, usually (B, T).

        Returns:
            (..., C), the same shape. nn.Linear works on the last axis only,
            so each position's vector goes through the network separately.
        """
        a = self.expand(h)  # (B, T, 4C)
        if self.activation == "gelu":
            a = F.gelu(a)
        elif self.activation == "relu":
            a = F.relu(a)
        return self.dropout(self.contract(a))  # (B, T, C)

    def _init_weights(self) -> None:
        """Keep the size of the vectors about the same on the way through.

        expand: N(0, 2/C). Each middle number is a sum of C products, so with
        variance-1 inputs it has variance 2. ReLU zeroes about half of them,
        which brings the average square back to about 1. GELU behaves
        almost the same way.

        contract: N(0, 1/4C). It sums 4C numbers of average square about 1,
        so the output comes out with variance about 1.

        Biases start at zero.
        """
        embedding_dim = self.expand.in_features
        hidden_dim = self.expand.out_features
        nn.init.normal_(self.expand.weight, mean=0.0, std=math.sqrt(2.0 / embedding_dim))
        nn.init.normal_(self.contract.weight, mean=0.0, std=math.sqrt(1.0 / hidden_dim))
        nn.init.zeros_(self.expand.bias)
        nn.init.zeros_(self.contract.bias)

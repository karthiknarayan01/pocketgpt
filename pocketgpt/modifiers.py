"""The two layers CoBPE adds to a transformer: modifier embeddings in, modifier predictions out.

A CoBPE position is a base token plus one value from each of G modifier
groups (see pocketgpt/cobpe.py). The transformer itself doesn't change. Only
what goes in and what comes out does.

In: the position's vector is the base's embedding plus one embedding per
group. "On the table." is the vector for "table", plus the vector for
"preposition on", plus "preposition capitalized", plus "determiner the",
plus "suffix .", plus the "nothing here" vector of every other group.

Out: the model has to say what comes next, base and modifiers. Scoring
every combination of base and modifiers at once would be an enormous
softmax. So the guess is split in two:

    p(base, m_1 .. m_G) = p(base) * p(m_1 | base) * ... * p(m_G | base)

The usual output layer scores the base. ModifierHead then scores each
group, knowing which base it's for. This follows the paper's default head
("gated refinement").
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class ModifierEmbedding(nn.Module):
    """One embedding per group value. A position adds up the embeddings of its G values.

    All groups share one table. Group g's values sit at rows offset_g to
    offset_g + K_g - 1, so a position's G values become G rows of the table.

    Args:
        group_sizes: K_g, how many values each group has.
        embedding_dim: C.
        init_std: starting spread. Use the token embedding's, so the two
            parts of a position's vector start at the same size.
    """

    def __init__(self, group_sizes: list[int], embedding_dim: int, init_std: float) -> None:
        super().__init__()
        self.register_buffer("offsets", group_offsets(group_sizes), persistent=False)
        self.table = nn.Embedding(sum(group_sizes), embedding_dim)
        nn.init.normal_(self.table.weight, mean=0.0, std=init_std)

    def forward(self, modifier_ids: torch.Tensor) -> torch.Tensor:
        """(B, T, G) group values -> (B, T, C), the sum of the G embeddings."""
        return self.table(modifier_ids + self.offsets).sum(dim=-2)


class ModifierHead(nn.Module):
    """Score every value of every group, given the hidden state h and the base b it's for.

    For one position:

        z_h = W_h rms(h)                 what the context says about the modifiers
        z_b = W_b rms(u_b)               what the base itself says
        a_g = sigmoid(w_g . h)           how much to trust the base, one gate per group
        z   = z_h + a * z_b              a_g scales group g's part of z_b
        z   = z + W_r silu(z)            a correction that can look across groups
        p(m_g | b) = softmax(group g's part of z)

    u_b is the base's row of the output layer. The output layer has already
    learned a vector per base for scoring bases, so the head reuses it
    instead of learning another one.

    Why each part is there:

    - The base matters. "table" takes "the" and "." all the time. "I" is
      always capitalized and never takes a determiner.
    - The context matters too. Right after a full stop, the next word
      starts a new sentence, so it's likely to be capitalized whatever
      it is.
    - The gate lets the model decide, group by group, how much the base
      should count.
    - Each group gets its own softmax, so on its own a group can't know
      what the others picked. W_r mixes all the scores before the split.
      That lets, say, a likely suffix "?" make a capital less likely.

    Starting weights, as in the authors' code: W_h and W_b small, so the
    first guess is close to uniform. The gate weights at 0, so every gate
    starts at sigmoid(0) = 0.5 and both parts get gradient. W_r at 0, so
    the correction starts switched off.

    Args:
        group_sizes: K_g, how many values each group has.
        embedding_dim: C.
    """

    def __init__(self, group_sizes: list[int], embedding_dim: int) -> None:
        super().__init__()
        self.group_sizes = list(group_sizes)
        total = sum(group_sizes)
        self.from_hidden = nn.Linear(embedding_dim, total, bias=False)
        self.from_base = nn.Linear(embedding_dim, total, bias=False)
        self.gate = nn.Linear(embedding_dim, len(group_sizes), bias=False)
        self.refine = nn.Linear(total, total, bias=False)
        # Which group each of the `total` scores belongs to. Used to stretch
        # G gate values to `total` numbers.
        group_of_score = torch.repeat_interleave(torch.arange(len(group_sizes)), torch.tensor(group_sizes))
        self.register_buffer("group_of_score", group_of_score, persistent=False)
        nn.init.normal_(self.from_hidden.weight, mean=0.0, std=0.001)
        nn.init.normal_(self.from_base.weight, mean=0.0, std=0.001)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.refine.weight)

    def forward(self, hidden: torch.Tensor, base_vectors: torch.Tensor) -> list[torch.Tensor]:
        """hidden (..., C) and the bases' output rows (..., C) -> one (..., K_g) score tensor per group."""
        gates = torch.sigmoid(self.gate(hidden))  # (..., G)
        scores = self.from_hidden(rms(hidden)) + gates[..., self.group_of_score] * self.from_base(rms(base_vectors))
        scores = scores + self.refine(F.silu(scores))
        return list(scores.split(self.group_sizes, dim=-1))


def rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Scale each vector to a root mean square of 1. Like layer norm, without the centring or learned weights."""
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


def group_offsets(group_sizes: list[int]) -> torch.Tensor:
    """Where each group's values start in a shared table: [0, K_1, K_1 + K_2, ...]."""
    return torch.tensor([0, *group_sizes[:-1]]).cumsum(dim=0)

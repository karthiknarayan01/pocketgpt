"""A transformer that reads and writes CoBPE positions: a base token plus G modifier values.

    rows        (B, T, 1 + G)     column 0 the base, columns 1 .. G the modifiers
        |  base embedding + ModifierEmbedding (the sum of G group embeddings)
        |  the same transformer blocks as TransformerLanguageModel
        v
    h           (B, T, C)
        |  unembedding                         -> base scores (B, T, V)
        |  ModifierHead(h, the target's base)  -> G score tensors (B, T, K_g)

The model scores a whole position, base and modifiers together:

    log p(position) = log p(base) + log p(m_1 | base) + ... + log p(m_G | base)

The loss is minus that, averaged over positions. So it's the loss of the
whole compound token, which is what makes bits per byte comparable with
BPE and bytes.

During training, the modifiers are scored for the real next base. When
writing text, the model first picks a base, then scores the modifiers for
that base, then picks them. See generate_rows.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from pocketgpt.kv_cache import KVCache
from pocketgpt.modifiers import ModifierEmbedding, ModifierHead
from pocketgpt.transformer import TransformerLanguageModel


class CoBPELanguageModel(nn.Module):
    """TransformerLanguageModel with modifier embeddings in and a modifier head out.

    Args:
        group_sizes: K_g, how many values each modifier group has.
        All other arguments go to TransformerLanguageModel. vocab_size is
        the number of base tokens.
    """

    def __init__(self, vocab_size: int, group_sizes: list[int], *args, **kwargs) -> None:
        super().__init__()
        self.backbone = TransformerLanguageModel(vocab_size, *args, **kwargs)
        embedding_dim = self.backbone.token_embedding.embedding_dim
        self.vocab_size = vocab_size
        self.context_length = self.backbone.context_length
        self.group_sizes = list(group_sizes)
        self.modifier_embedding = ModifierEmbedding(group_sizes, embedding_dim, self.backbone.embedding_init_std)
        self.modifier_head = ModifierHead(group_sizes, embedding_dim)

    def forward(
        self, rows: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Base scores, and the average loss per position if targets are given.

        Args:
            rows: (B, T, 1 + G) int64 inputs.
            targets: optional (B, T, 1 + G) int64, the real next positions.

        Returns:
            logits: (B, T, V) scores for the next base. The modifier scores
                depend on which base comes next, so they aren't returned
                here. See modifier_logits.
            loss: minus the average log-probability of the target
                positions, base and modifiers together, or None.
        """
        hidden = self.hidden_states(rows)
        logits = self.backbone.unembedding(hidden)
        if targets is None:
            return logits, None
        return logits, -self._log_probs(hidden, logits, targets).mean()

    def hidden_states(
        self, rows: torch.Tensor, cache: KVCache | None = None, padding: torch.Tensor | None = None
    ) -> torch.Tensor:
        """(B, T, 1 + G) rows -> (B, T, C), the input to both output layers. `cache` and `padding` work as in the backbone."""
        modifiers = self.modifier_embedding(rows[..., 1:])
        return self.backbone.hidden_states(rows[..., 0], extra_input=modifiers, cache=cache, padding=padding)

    def new_cache(self, batch_size: int) -> KVCache:
        """An empty KV cache. The blocks are the backbone's, so the cache is too."""
        return self.backbone.new_cache(batch_size)

    def modifier_logits(self, hidden: torch.Tensor, bases: torch.Tensor) -> list[torch.Tensor]:
        """Scores for each group's values, given the hidden states (..., C) and the bases (...) they're for."""
        base_vectors = self.backbone.unembedding.weight[bases]  # (..., C)
        return self.modifier_head(hidden, base_vectors)

    def target_log_probs(self, rows: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """(B, T) log-probabilities of each target position, base and modifiers together. Used by BLiMP."""
        hidden = self.hidden_states(rows)
        return self._log_probs(hidden, self.backbone.unembedding(hidden), targets)

    def _log_probs(self, hidden: torch.Tensor, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """log p(base) plus log p(m_g | base) for every group, at every position. (B, T)."""
        bases = targets[..., 0]
        total = pick(logits, bases)
        for group, group_logits in enumerate(self.modifier_logits(hidden, bases)):
            total = total + pick(group_logits, targets[..., 1 + group])
        return total


def pick(logits: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """log_softmax(logits) at `ids`, along the last dimension. (..., K) and (...) -> (...)."""
    return F.log_softmax(logits.float(), dim=-1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def generate_rows(
    model: CoBPELanguageModel,
    prompt_rows: torch.Tensor,
    max_new_positions: int,
    temperature: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Add `max_new_positions` sampled positions to each sequence in `prompt_rows`.

    The same loop as pocketgpt.generate.generate, with one more step. For
    each new position:
        1. Run the model on the last context_length positions.
        2. Draw the base from the scores at the last position.
        3. Score the modifiers for that base and draw one value per group.
        4. Put the row on the end and go again.

    Temperature divides every set of scores, the base's and each group's.

    Args:
        prompt_rows: (B, T0, 1 + G) int64, with T0 at least 1.

    Returns:
        (B, T0 + max_new_positions, 1 + G) int64.
    """
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    rows = prompt_rows
    for _ in range(max_new_positions):
        hidden = model.hidden_states(rows[:, -model.context_length :])[:, -1]  # (B, C)
        new_row = draw_row(model, hidden, temperature, generator)  # (B, 1 + G)
        rows = torch.cat([rows, new_row[:, None, :]], dim=1)
    return rows


def draw_row(
    model: CoBPELanguageModel, hidden: torch.Tensor, temperature: float, generator: torch.Generator | None
) -> torch.Tensor:
    """Steps 2 and 3 of generate_rows: draw a base from (B, C) hidden states, then its modifiers. (B, 1 + G)."""
    base = draw(model.backbone.unembedding(hidden), temperature, generator)  # (B,)
    values = [draw(scores, temperature, generator) for scores in model.modifier_logits(hidden, base)]
    return torch.stack([base, *values], dim=-1)


def draw(logits: torch.Tensor, temperature: float, generator: torch.Generator | None) -> torch.Tensor:
    """Sample one id per row from (B, K) scores at the given temperature. Returns (B,)."""
    probs = torch.softmax(logits.float() / temperature, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)

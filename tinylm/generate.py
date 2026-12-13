"""Producing text from a trained next-token model, one token at a time."""

from __future__ import annotations

import torch
from torch import nn


@torch.no_grad()
def generate(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Extend each sequence in `prompt_ids` by `max_new_tokens` sampled tokens.

    The loop is the whole idea of autoregressive generation:
        1. run the model on everything so far,
        2. keep only the logits at the last position (the prediction for the
           token that comes next),
        3. turn them into probabilities and draw one token,
        4. append it and repeat.

    Temperature divides the logits before the softmax. With logits [2, 1, 0]:
        T = 1.0 -> probabilities [0.67, 0.24, 0.09]
        T = 0.5 -> logits [4, 2, 0]     -> [0.87, 0.12, 0.02]  (sharper)
        T = 2.0 -> logits [1, 0.5, 0]   -> [0.51, 0.31, 0.19]  (flatter)
    As T approaches 0 the draw approaches always taking the highest-scoring
    token; large T approaches uniform noise.

    Args:
        model: returns (logits, loss) for a (B, T) batch of ids.
        prompt_ids: (B, T0) int64 ids to start from; T0 must be at least 1.
        max_new_tokens: how many tokens to append.
        temperature: must be > 0.
        generator: optional RNG for reproducible sampling.

    Returns:
        (B, T0 + max_new_tokens) int64 ids, prompt included.
    """
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    ids = prompt_ids
    for _ in range(max_new_tokens):
        logits, _ = model(ids)
        last_logits = logits[:, -1, :] / temperature  # (B, V)
        probs = torch.softmax(last_logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1, generator=generator)  # (B, 1)
        ids = torch.cat([ids, next_id], dim=1)
    return ids

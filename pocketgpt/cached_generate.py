"""Writing text with a KV cache: run the prompt once, then one new position per step.

This gives the same text as pocketgpt.generate.generate (and generate_rows for
CoBPE) as long as everything fits in the window: the prompt plus the new
tokens, at most context_length positions. It's just much less work. See
pocketgpt/kv_cache.py for why.

Past the window, the two differ, and the reason is the position vectors.
The plain loop slides the window by one each step. The token that was at
position 200 is then at position 199, so its position vector changes, and
so do its keys and values in every block. Nothing in a cache would still be
right, and keeping one would save nothing.

So when the cache is full, this loop starts it again from the last half of
the window:

    window 256, cache full after 256 positions
    -> forget the cache, run the last 128 tokens as a new prompt
    -> 128 more steps of one position each, then the same again

Every token is still written with at least 128 tokens of context, and the
model is only ever asked about positions it was trained on. Each refill
costs one run over 128 positions, and it's needed once every 128 tokens.
"""

from __future__ import annotations

import torch
from torch import nn

from pocketgpt.cobpe_model import CoBPELanguageModel, draw, draw_row


@torch.no_grad()
def generate_cached(
    model: nn.Module,
    prompt: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Add `max_new_tokens` sampled positions to each sequence in `prompt`, using a KV cache.

    The loop:
        1. Run the prompt (its last context_length positions) and fill the
           cache. Keep the hidden state at the last position.
        2. Draw the next token from it, the same way the plain loop does.
        3. If the cache is full, empty it and run the last half window
           again. Otherwise run only the new token.
        4. Go back to 2.

    Args:
        model: a TransformerLanguageModel or a CoBPELanguageModel.
        prompt: (B, T0) ids, or (B, T0, 1 + G) CoBPE rows. T0 at least 1.
        max_new_tokens: how many positions to add.
        temperature: must be above 0.
        generator: optional random number generator, for repeatable output.

    Returns:
        The prompt with the new positions on the end: (B, T0 + max_new_tokens),
        or (B, T0 + max_new_tokens, 1 + G).
    """
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    context_length = model.context_length
    refill_length = max(1, context_length // 2)
    cache = model.new_cache(prompt.shape[0])
    ids = prompt
    hidden = model.hidden_states(ids[:, -context_length:], cache=cache)[:, -1]  # (B, C)
    for step in range(max_new_tokens):
        new = next_position(model, hidden, temperature, generator)  # (B,) or (B, 1 + G)
        ids = torch.cat([ids, new[:, None]], dim=1)
        if step == max_new_tokens - 1:
            break  # the last token needs no hidden state after it
        if cache.length == cache.max_length:
            cache.reset()
            window = ids[:, -refill_length:]
        else:
            window = ids[:, -1:]
        hidden = model.hidden_states(window, cache=cache)[:, -1]
    return ids


def next_position(
    model: nn.Module, hidden: torch.Tensor, temperature: float, generator: torch.Generator | None
) -> torch.Tensor:
    """Draw the next position from the (B, C) hidden states: a token id each, or a CoBPE row each."""
    if isinstance(model, CoBPELanguageModel):
        return draw_row(model, hidden, temperature, generator)
    return draw(model.unembedding(hidden), temperature, generator)

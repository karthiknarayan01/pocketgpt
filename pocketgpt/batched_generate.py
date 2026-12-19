"""Writing several sequences at once, each with its own prompt, length and temperature.

One position per step is too little work to keep a processor busy. Most
of each step is spent reading the weights (see pocketgpt/quantize.py). With 8
sequences side by side, every weight that's read is used 8 times instead
of once, so 8 tokens come out for nearly the price of 1.

The catch is that the prompts have different lengths. A batch is one
tensor, so every row must have the same number of slots. The shorter
prompts are padded on the left:

    slot      0     1     2     3
    row 0:    The   cat   sat   on
    row 1:    pad   pad   Hi    there

Now every row ends at slot 3, and the next token goes in slot 4 for all of
them. The cache marks the padded slots, so attention never looks at them,
and each row's positions count only its real tokens. "Hi" is at position 0,
exactly as if row 1 had been written alone. See pocketgpt/kv_cache.py.

Rows can also finish at different times. A finished row is dropped from
the batch and from the cache, so it costs nothing after that.

When the cache is full, every row starts again from the last half of its
own window, like generate_cached does for one sequence. The padding takes
slots too, so a padded row reaches that point a little sooner than it would
alone. After the restart, every row has the same length, so there's no
padding any more.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import torch
from torch import nn

from pocketgpt.cached_generate import next_position


@dataclass
class Request:
    """One sequence to write.

    prompt: (T0,) ids, or (T0, 1 + G) CoBPE rows. T0 at least 1.
    max_new_tokens: how many positions to add.
    temperature: must be above 0.
    """

    prompt: torch.Tensor
    max_new_tokens: int
    temperature: float = 1.0


@torch.no_grad()
def generate_batch(
    model: nn.Module, requests: list[Request], generator: torch.Generator | None = None
) -> Iterator[list[torch.Tensor | None]]:
    """Write every request side by side. Yields once per step.

    Each yield is a list with one entry per request, in the order given:
    the new token (an id, or a CoBPE row), or None for a request that has
    already finished. The generator stops when every request is done.

    The loop:
        1. Pad the prompts on the left and run them together, filling a
           fresh cache.
        2. Draw one new token per row, each at its own temperature.
        3. Drop the rows that have all their tokens, from the batch and
           the cache.
        4. If the cache is full, go back to 1 with each row's last half
           window. Otherwise run the new tokens and go to 2.
    """
    for request in requests:
        if request.temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {request.temperature}")
    device = next(model.parameters()).device
    sequences = [request.prompt.to(device) for request in requests]
    written = [0] * len(requests)
    active = [i for i, request in enumerate(requests) if request.max_new_tokens > 0]
    if not active:
        return
    window = model.context_length
    cache, hidden = prefill(model, [sequences[i][-window:] for i in active])

    while active:
        temperature = torch.tensor([[requests[i].temperature] for i in active], device=device)
        new = next_position(model, hidden, temperature, generator)  # (B,) or (B, 1 + G)
        step: list[torch.Tensor | None] = [None] * len(requests)
        for row, i in enumerate(active):
            sequences[i] = torch.cat([sequences[i], new[row][None]])
            written[i] += 1
            step[i] = new[row]
        yield step

        still_going = [row for row, i in enumerate(active) if written[i] < requests[i].max_new_tokens]
        if not still_going:
            return
        if len(still_going) < len(active):
            rows = torch.tensor(still_going, device=device)
            cache.keep_rows(rows)
            new = new[rows]
            active = [active[row] for row in still_going]

        if cache.length == cache.max_length:
            refill = max(1, window // 2)
            cache, hidden = prefill(model, [sequences[i][-refill:] for i in active])
        else:
            hidden = model.hidden_states(new[:, None], cache=cache)[:, -1]


def prefill(model: nn.Module, prompts: list[torch.Tensor]) -> tuple:
    """Pad the prompts on the left, run them in one pass, and return the filled cache and each row's last hidden state."""
    batch, padding = pad_left(prompts)
    cache = model.new_cache(len(prompts))
    hidden = model.hidden_states(batch, cache=cache, padding=padding)[:, -1]  # (B, C)
    return cache, hidden


def pad_left(sequences: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Stack sequences of different lengths, padding each one on the left with zeros.

    Returns:
        batch: (B, L) ids or (B, L, 1 + G) rows, with L the longest length.
        padding: (B, L) bool, True at the padded slots.
    """
    longest = max(len(s) for s in sequences)
    first = sequences[0]
    batch = torch.zeros(len(sequences), longest, *first.shape[1:], dtype=first.dtype, device=first.device)
    padding = torch.ones(len(sequences), longest, dtype=torch.bool, device=first.device)
    for row, sequence in enumerate(sequences):
        batch[row, longest - len(sequence) :] = sequence
        padding[row, longest - len(sequence) :] = False
    return batch, padding

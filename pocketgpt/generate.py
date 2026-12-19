"""Writing text with a trained next-token model, one token at a time."""

from __future__ import annotations

import torch
from torch import nn

from pocketgpt.cached_generate import generate_cached
from pocketgpt.cobpe_model import CoBPELanguageModel, generate_rows


@torch.no_grad()
def generate(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    generator: torch.Generator | None = None,
    context_length: int | None = None,
) -> torch.Tensor:
    """Add `max_new_tokens` sampled tokens to the end of each sequence in `prompt_ids`.

    The loop below is all there is to generation:
        1. Run the model on everything we have so far, or on the last
           `context_length` tokens if the model can't take more than that.
        2. Keep only the scores at the last position. That's the guess for
           the next token.
        3. Turn the scores into probabilities and draw one token with them.
        4. Put it on the end and go again.

    Temperature divides the scores before the softmax. Say the scores are
    [2, 1, 0]:
        T = 1.0 -> probabilities [0.67, 0.24, 0.09]
        T = 0.5 -> scores [4, 2, 0]   -> [0.87, 0.12, 0.02]  (sharper)
        T = 2.0 -> scores [1, 0.5, 0] -> [0.51, 0.31, 0.19]  (flatter)
    The closer T gets to 0, the more often we just take the top token. A
    large T makes the draw close to random.

    Args:
        model: returns (logits, loss) for a (B, T) batch of ids.
        prompt_ids: (B, T0) int64 ids to start from. T0 must be at least 1.
        max_new_tokens: how many tokens to add.
        temperature: must be above 0.
        generator: optional random number generator, for repeatable output.
        context_length: if set, only the last this-many tokens are fed to
            the model at each step. The sequence we return still keeps every
            token.

    Returns:
        (B, T0 + max_new_tokens) int64 ids, with the prompt at the front.
    """
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    ids = prompt_ids
    for _ in range(max_new_tokens):
        window = ids if context_length is None else ids[:, -context_length:]
        logits, _ = model(window)
        last_logits = logits[:, -1, :] / temperature  # (B, V)
        probs = torch.softmax(last_logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1, generator=generator)  # (B, 1)
        ids = torch.cat([ids, next_id], dim=1)
    return ids


def write_text(
    model: nn.Module,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    device: torch.device,
    temperature: float = 1.0,
    context_length: int | None = None,
    use_cache: bool = True,
) -> str:
    """Encode the prompt, sample `max_new_tokens` more positions, and decode everything.

    Transformers use the KV cache unless use_cache is False. See
    pocketgpt/cached_generate.py. The bigram model has no attention, so there's
    nothing to cache, and it always uses the plain loop. A CoBPE model picks
    a base and its modifiers at each position, so without the cache it has
    its own plain loop, generate_rows.
    """
    prompt_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    if use_cache and hasattr(model, "new_cache"):
        out = generate_cached(model, prompt_ids, max_new_tokens, temperature=temperature)
    elif isinstance(model, CoBPELanguageModel):
        out = generate_rows(model, prompt_ids, max_new_tokens, temperature=temperature)
    else:
        out = generate(model, prompt_ids, max_new_tokens, temperature=temperature, context_length=context_length)
    return tokenizer.decode(out[0].tolist())

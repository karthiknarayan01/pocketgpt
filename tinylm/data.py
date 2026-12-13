"""Turning one long stream of token ids into training batches.

A language model is trained to predict the next token from the tokens before
it. That means the training labels come for free from the text itself: if the
text is "hello", then

    input   h  e  l  l
    target  e  l  l  o

Each position is one training example ("after h comes e", "after e comes l",
...). So a window of T+1 consecutive tokens gives T examples at once: the first
T tokens are the input `x`, and the same window shifted left by one is the
target `y`.

Training picks many such windows at random positions in the corpus and stacks
them into a batch of shape (batch_size, context_length).
"""

from __future__ import annotations

from pathlib import Path

import torch

from tinylm.tokenizer import ByteTokenizer


def load_token_ids(path: str | Path, tokenizer: ByteTokenizer) -> torch.Tensor:
    """Read a UTF-8 text file and return its token ids as a 1-D int64 tensor.

    int64 ("long") is what `nn.Embedding` and `F.cross_entropy` expect for
    indices, so the conversion happens once here instead of every step.
    """
    text = Path(path).read_text(encoding="utf-8")
    return torch.tensor(tokenizer.encode(text), dtype=torch.long)


def split_train_val(token_ids: torch.Tensor, val_fraction: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Split the stream into a training part and a held-out validation part.

    The split is a single cut, not a random shuffle of positions. Windows are
    contiguous, so shuffling positions would put almost every validation
    window right next to (and overlapping) a training window, and the
    validation loss would mostly measure memorisation.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
    cut = int(len(token_ids) * (1.0 - val_fraction))
    return token_ids[:cut], token_ids[cut:]


def sample_batch(
    token_ids: torch.Tensor,
    batch_size: int,
    context_length: int,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pick `batch_size` random windows and return (x, y), each (B, T).

    For a window starting at position s:
        x = token_ids[s     : s + T]
        y = token_ids[s + 1 : s + T + 1]
    so y[b, t] is the token that follows x[b, t] in the corpus.

    The last valid start is len - T - 1, because y needs one token past the
    end of x. `torch.randint`'s upper bound is exclusive, hence len - T.
    """
    num_starts = len(token_ids) - context_length
    if num_starts < 1:
        raise ValueError(
            f"need more than {context_length} tokens to build a window, got {len(token_ids)}"
        )
    starts = torch.randint(0, num_starts, (batch_size,), generator=generator)
    # offsets is [0, 1, ..., T-1]; adding it to each start gives a (B, T) grid
    # of positions, which indexes the whole batch in one gather instead of a
    # Python loop over windows.
    offsets = torch.arange(context_length)
    positions = starts[:, None] + offsets[None, :]
    x = token_ids[positions]
    y = token_ids[positions + 1]
    return x, y

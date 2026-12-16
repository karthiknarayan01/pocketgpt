"""Turning one long list of token ids into training batches.

The model learns to guess the next token from the ones before it. So nobody
has to label the data. The text labels itself. Take the text "hello":

    input   h  e  l  l
    target  e  l  l  o

Each column is one example. After h comes e. After e comes l. And so on. So
if we cut out T+1 tokens in a row, we get T examples at once. The first T
tokens are the input x. The same tokens moved one step to the left are the
target y.

During training we cut many of these windows from random places in the text
and stack them into a batch of shape (batch_size, context_length).
"""

from __future__ import annotations

from pathlib import Path

import torch



def load_token_ids(path: str | Path, tokenizer) -> torch.Tensor:
    """Read a UTF-8 text file and return its tokens as a tensor.

    For bytes and BPE that's one id per position, a (N,) int64 tensor.
    `nn.Embedding` and `F.cross_entropy` both want int64 (also called
    "long"), so we convert once here.

    For CoBPE it's one row of 1 + G numbers per position, a (N, 1 + G)
    tensor. That's 9 numbers a position instead of 1, so it's kept as int32
    to halve the memory. The batches are turned into int64 when they're cut
    out, which costs almost nothing.
    """
    text = Path(path).read_text(encoding="utf-8")
    if hasattr(tokenizer, "encode_flat"):
        flat = tokenizer.encode_flat(text)
        columns = 1 + len(tokenizer.group_sizes)
        return torch.tensor(flat, dtype=torch.int32).view(-1, columns)
    return torch.tensor(tokenizer.encode(text), dtype=torch.long)


def position_byte_lengths(tokenizer, token_ids: torch.Tensor) -> torch.Tensor:
    """How many bytes of text each position of `token_ids` stands for. (N,) int64.

    Used to report loss per byte. For bytes and BPE it only depends on the
    token. For CoBPE it also depends on the modifiers.
    """
    if hasattr(tokenizer, "byte_length_tables"):
        base_lengths, group_lengths = tokenizer.byte_length_tables()
        total = torch.tensor(base_lengths)[token_ids[:, 0].long()]
        for group, lengths in enumerate(group_lengths):
            total += torch.tensor(lengths)[token_ids[:, 1 + group].long()]
        return total
    return torch.tensor(tokenizer.token_byte_lengths())[token_ids]


def split_train_val(token_ids: torch.Tensor, val_fraction: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Cut the token list into a training part and a validation part.

    We make one cut near the end. We don't pick validation positions at
    random. Windows overlap with their neighbours, so if validation spots
    were scattered around, almost every validation window would share most
    of its bytes with some training window. The validation loss would then
    mostly tell us how well the model memorised the training text.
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
    """Pick `batch_size` random windows and return (x, y). Both are (B, T), or (B, T, 1 + G) for CoBPE.

    For a window that starts at position s:
        x = token_ids[s     : s + T]
        y = token_ids[s + 1 : s + T + 1]
    So y[b, t] is the token that comes right after x[b, t] in the text.

    y needs one token past the end of x, so the last start we can use is
    len - T - 1. The upper bound of `torch.randint` is left out of the range,
    which is why we pass len - T.
    """
    num_starts = len(token_ids) - context_length
    if num_starts < 1:
        raise ValueError(
            f"need more than {context_length} tokens to build a window, got {len(token_ids)}"
        )
    starts = torch.randint(0, num_starts, (batch_size,), generator=generator)
    # offsets is [0, 1, ..., T-1]. Adding it to every start gives a (B, T)
    # grid of positions. One indexing step then pulls out the whole batch,
    # so we don't need a Python loop over the windows.
    offsets = torch.arange(context_length)
    positions = starts[:, None] + offsets[None, :]
    x = token_ids[positions].long()
    y = token_ids[positions + 1].long()
    return x, y

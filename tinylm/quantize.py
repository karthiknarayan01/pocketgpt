"""int8 weights: store every weight matrix in 1 byte per number instead of 4.

A trained weight is a float32, 4 bytes. Most of those 32 bits don't matter
much to the model. int8 keeps 256 levels, -127 to 127 (and -128, which we
don't use), with one float32 scale shared by a whole row:

    scale = max |w| in the row / 127
    q     = round(w / scale)          an integer from -127 to 127
    w'    = q * scale                 what the model uses instead of w

Example, a row of 4 weights:

    w      = [0.50, -1.27, 0.03, 0.90]
    scale  = 1.27 / 127 = 0.01
    q      = [50, -127, 3, 90]
    w'     = [0.50, -1.27, 0.03, 0.90]

Here every weight lands exactly on a level. In general each one moves by at
most half a level, scale / 2. That's the error int8 adds.

Why one scale per row and not one for the whole matrix: a single large
weight sets the scale. With one scale for the whole matrix, one outlier
anywhere makes the levels coarse for every row. With one per row, it only
affects its own row. For a (C_out, C_in) linear layer, a row is everything
that feeds one output number. For an embedding table, a row is one token's
vector. quantize_model(granularity="tensor") uses one scale per matrix, so
the difference can be measured.

What gets smaller: every nn.Linear and nn.Embedding. Layer norm weights and
biases stay float32. They're a few thousand numbers.

What doesn't get faster: the matrix multiplications. Each forward turns q
back into float32 (q * scale) and multiplies in float32, because PyTorch
has no int8 matrix multiplication on the Mac's GPU. So this is about
memory, on disk and in RAM: 4x less for the weights. Faster int8 needs
int8 kernels, which are hardware-specific.

Tied embeddings stay tied. The token embedding and the output layer are one
(V, C) matrix, and one row is one token either way. So both use the same
int8 numbers and the same per-row scales.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

INT8_MAX = 127
GRANULARITIES = ("channel", "tensor")


def quantize_rows(weight: torch.Tensor, granularity: str = "channel") -> tuple[torch.Tensor, torch.Tensor]:
    """Turn a (rows, cols) float matrix into int8 numbers and float scales.

    Returns:
        q: (rows, cols) int8.
        scale: (rows, 1) float. Every row has its own scale with
            granularity "channel". With "tensor" they're all the same.
    """
    if granularity not in GRANULARITIES:
        raise ValueError(f"unknown granularity {granularity!r}, expected one of {GRANULARITIES}")
    weight = weight.detach().float()
    if granularity == "channel":
        largest = weight.abs().amax(dim=1, keepdim=True)
    else:
        largest = weight.abs().max().expand(weight.shape[0], 1)
    # A row of zeros would give a scale of 0, and 0 / 0 below. Any scale
    # works for it, since every q is 0 anyway.
    scale = largest.clamp(min=1e-12) / INT8_MAX
    q = torch.round(weight / scale).clamp(-INT8_MAX, INT8_MAX).to(torch.int8)
    return q, scale


class Int8Linear(nn.Module):
    """A linear layer whose (C_out, C_in) weight is stored as int8 rows plus one scale per row.

    Built from int8 numbers and scales that already exist, so two modules
    can share them. That's how tied embeddings stay tied.
    """

    def __init__(self, q: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None = None) -> None:
        super().__init__()
        self.register_buffer("q", q)
        self.register_buffer("scale", scale)
        self.bias = None if bias is None else nn.Parameter(bias.detach().clone(), requires_grad=False)
        self.out_features, self.in_features = q.shape

    @property
    def weight(self) -> torch.Tensor:
        """The weight the model actually uses: q * scale, as float. (C_out, C_in)."""
        return self.q.to(self.scale.dtype) * self.scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class Int8Embedding(nn.Module):
    """An embedding table stored as int8 rows plus one scale per row.

    A lookup only needs the rows it picks, so only those are turned back
    into floats.
    """

    def __init__(self, q: torch.Tensor, scale: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("q", q)
        self.register_buffer("scale", scale)
        self.num_embeddings, self.embedding_dim = q.shape

    @property
    def weight(self) -> torch.Tensor:
        """The whole table as float, q * scale. (V, C)."""
        return self.q.to(self.scale.dtype) * self.scale

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(ids, self.q).to(self.scale.dtype) * F.embedding(ids, self.scale)


def quantize_model(model: nn.Module, granularity: str = "channel") -> nn.Module:
    """Replace every nn.Linear and nn.Embedding in `model` with its int8 version. Changes `model` in place.

    Modules that share one weight tensor (tied embeddings) end up sharing
    one set of int8 numbers and scales. A matrix is only quantized once.
    """
    shared: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def int8_of(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        key = id(weight)
        if key not in shared:
            shared[key] = quantize_rows(weight, granularity)
        return shared[key]

    # Collect first, then replace. Changing modules while walking over them
    # would change what the walk sees.
    targets = [
        (parent, name, child)
        for parent in model.modules()
        for name, child in parent.named_children()
        if isinstance(child, (nn.Linear, nn.Embedding))
    ]
    for parent, name, child in targets:
        q, scale = int8_of(child.weight)
        if isinstance(child, nn.Linear):
            replacement = Int8Linear(q, scale, child.bias)
        else:
            replacement = Int8Embedding(q, scale)
        setattr(parent, name, replacement.to(child.weight.device))
    return model


def model_bytes(model: nn.Module) -> int:
    """Bytes of everything the model saves: its weights, int8 numbers and scales.

    A tensor shared by two modules is counted once. Buffers that aren't
    saved, like the causal masks, aren't counted: they're rebuilt when the
    model is made.
    """
    seen: set[int] = set()
    total = 0
    for tensor in model.state_dict().values():
        key = tensor.untyped_storage().data_ptr()
        if key in seen:
            continue
        seen.add(key)
        total += tensor.numel() * tensor.element_size()
    return total

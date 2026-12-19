"""A KV cache: keep every position's keys and values so writing the next token doesn't redo old work.

Writing text without a cache, each new token runs the model over the whole
window again:

    step 1:  "The"                  -> run 1 position,   keep the last guess
    step 2:  "The cat"              -> run 2 positions,  keep the last guess
    step 3:  "The cat sat"          -> run 3 positions,  keep the last guess
    ...
    step T:  T positions

Most of that is repeated. Position 1's key and value in block 1 depend
only on positions 0 and 1, and the causal mask means later tokens never
change them. The same goes for every block. So the work for position 1 is
done again at step 2, 3, 4 and so on, all the way to T.

The only thing a new position needs from the old ones, in any block, is
their keys and values. Queries are only used by the position asking.
Everything after attention, like the feed-forward layer, works on one
position at a time. So we keep each block's keys and values:

    step 1:  run "The" (the prompt), store its keys and values in every block
    step 2:  run only "cat". Its query looks at the stored keys of "The"
             plus its own. Then store its key and value too.
    step 3:  run only "sat", and so on.

Each step now runs one position instead of the whole window. Attention
still looks back at every earlier position, so that part grows with the
length. But the big matrix multiplications, for q, k, v, the output
projection and the feed-forward layer, are done once per position instead
of once per position per step.

Shapes. For each of the L blocks there's one LayerCache with two buffers:

    keys, values    (B, N, max_length, H)

Only the first `length` positions are filled. The buffers are made at full
size once, so appending is a copy into place and never a reallocation.

Batches of different lengths. To write several sequences side by side,
the shorter prompts are padded on the left, so every row ends at the same
slot and the next token goes in the same place for all of them:

    slot      0     1     2     3
    row 0:    The   cat   sat   on        no padding
    row 1:    pad   pad   Hi    there     2 slots of padding

KVCache.padding marks the padded slots. Attention never looks at them,
and positions count only real tokens, so "Hi" is at position 0 in row 1,
exactly as if it had been written alone.

Memory: 2 x L x B x N x max_length x H numbers. For the 12M model, with
L = 7, N = 6, H = 64 and a window of 256, that's 2 x 7 x 6 x 256 x 64 =
1.4M numbers per sequence, or 5.5 MB in float32.
"""

from __future__ import annotations

import torch


class LayerCache:
    """The keys and values one attention layer has seen so far, for a batch of sequences.

    Args:
        batch_size: B, sequences written side by side.
        num_heads: N.
        max_length: the most positions the cache can hold. The model's
            context length.
        head_size: H.
        device, dtype: where and how to store the numbers. Use the model's.
    """

    def __init__(
        self,
        batch_size: int,
        num_heads: int,
        max_length: int,
        head_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        shape = (batch_size, num_heads, max_length, head_size)
        self.keys = torch.zeros(shape, device=device, dtype=dtype)
        self.values = torch.zeros(shape, device=device, dtype=dtype)
        self.max_length = max_length
        self.length = 0
        # (B, max_length), True at padded slots. Shared by every layer of a
        # KVCache, which sets it. See KVCache.
        self.padding = torch.zeros(batch_size, max_length, dtype=torch.bool, device=device)

    def append(self, keys: torch.Tensor, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Store the new positions' keys and values, and return everything stored so far.

        Args:
            keys, values: (B, N, t, H) for the t new positions.

        Returns:
            keys, values: (B, N, length, H), old positions first, then the
            new ones.
        """
        new = keys.shape[2]
        end = self.length + new
        if end > self.max_length:
            raise ValueError(f"the cache holds {self.max_length} positions, but {end} were asked for")
        self.keys[:, :, self.length : end] = keys
        self.values[:, :, self.length : end] = values
        self.length = end
        return self.keys[:, :, :end], self.values[:, :, :end]


class KVCache:
    """One LayerCache per transformer block.

    Every block sees the same positions, so all of them always hold the
    same number. `length` is that number: the slot the next token goes in.

    `padding` is (B, max_length), True at padded slots. All layers share
    this one tensor.
    """

    def __init__(self, layers: list[LayerCache]) -> None:
        self.layers = layers
        self._share_padding(layers[0].padding)

    @property
    def length(self) -> int:
        return self.layers[0].length

    @property
    def max_length(self) -> int:
        return self.layers[0].max_length

    @property
    def batch_size(self) -> int:
        return self.padding.shape[0]

    def reset(self) -> None:
        """Forget everything. The buffers stay, so the next prompt fills them in place."""
        for layer in self.layers:
            layer.length = 0
        self.padding.zero_()

    def mark_padding(self, padding: torch.Tensor) -> None:
        """Record which of the next t slots are padding. (B, t) bool. Call before running them."""
        self.padding[:, self.length : self.length + padding.shape[1]] = padding

    def positions(self, time: int) -> torch.Tensor:
        """Position ids for the next `time` slots, counting real tokens only. (B, time).

        Slot j's position is how many real tokens come before it. A padded
        slot gets the position of the next real token. It's never looked
        at, so any position would do.
        """
        end = self.length + time
        real_before = (~self.padding[:, :end]).long().cumsum(dim=1) - (~self.padding[:, :end]).long()
        return real_before[:, self.length :]

    def keep_rows(self, rows: torch.Tensor) -> None:
        """Keep only these rows of the batch, in this order. Used when some sequences finish early."""
        for layer in self.layers:
            layer.keys = layer.keys[rows]
            layer.values = layer.values[rows]
        self._share_padding(self.padding[rows])

    def _share_padding(self, padding: torch.Tensor) -> None:
        self.padding = padding
        for layer in self.layers:
            layer.padding = padding

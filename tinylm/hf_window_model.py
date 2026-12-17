"""GPT-2 that can be handed inputs longer than its window, for scoring.

This file is copied into every exported folder, and loaded from there with
trust_remote_code=True. So it may only import torch and transformers.

GPT-2 has one learned vector per position, n_positions of them. Give it
more tokens than that and the position lookup fails with "index out of
range". Some of BabyLM's tasks have long inputs. Entity tracking contexts
run up to about 1,000 characters, which is 1,000 byte tokens or over 300
BPE tokens, and our window is 256.

For scoring, only the last tokens matter: the pipeline scores the end of
each input, the completion, and throws the other positions away. So each
row that's too long is run on its last n_positions real tokens only:

    row of 300 real tokens, window 256
    -> run tokens 44 to 299, the way the model saw text in training
    -> their scores go at positions 44 to 299
    -> positions 0 to 43 get scores of 0. Nothing reads them.

The model can't see further back than its window anyway. So this is all
it could do with a longer input. Inputs that fit go through the plain
GPT-2 forward, unchanged.

Rows are padded on the right, as the pipeline does: a row's real tokens
are its first attention_mask.sum() positions.
"""

from __future__ import annotations

import torch
from transformers import GPT2LMHeadModel
from transformers.modeling_outputs import CausalLMOutputWithCrossAttentions


class WindowedGPT2LMHeadModel(GPT2LMHeadModel):
    """GPT2LMHeadModel that scores a too-long row on its last n_positions tokens."""

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        window = self.config.n_positions
        if input_ids is None or input_ids.shape[1] <= window or labels is not None:
            return super().forward(input_ids=input_ids, attention_mask=attention_mask, labels=labels, **kwargs)
        batch, time = input_ids.shape
        if attention_mask is None:
            lengths = torch.full((batch,), time, device=input_ids.device)
        else:
            lengths = attention_mask.sum(dim=1)
        logits = torch.zeros(batch, time, self.config.vocab_size, device=input_ids.device, dtype=self.lm_head.weight.dtype)
        for row in range(batch):
            end = int(lengths[row])
            start = max(0, end - window)
            if end == 0:
                continue
            out = super().forward(input_ids=input_ids[row : row + 1, start:end])
            logits[row, start:end] = out.logits[0]
        return CausalLMOutputWithCrossAttentions(logits=logits)

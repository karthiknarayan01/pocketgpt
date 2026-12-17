"""Two helpers that make training steadier: a learning-rate schedule and gradient clipping."""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch

SCHEDULES = ("constant", "cosine")


def learning_rate_at(
    step: int,
    total_steps: int,
    peak_lr: float,
    schedule: str = "cosine",
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.1,
) -> float:
    """Return the learning rate to use at `step` (counting from 0).

    "constant" always returns peak_lr.

    "cosine" has two phases:

        warm-up   steps 0 .. warmup_steps-1: rise in a straight line from
                  peak_lr / warmup_steps up to peak_lr
        decay     the rest: follow half a cosine wave from peak_lr down to
                  min_lr_ratio * peak_lr, reached at the last step

    Warm-up matters because the first steps are the riskiest. The weights
    are random, the gradients can be large, and Adam has barely started
    measuring how big each weight's gradients usually are. Small steps at
    the start avoid one bad update throwing the model somewhere it can't
    easily come back from.

    The decay matters at the end. With a fixed rate, the model keeps taking
    steps of the same size around the bottom of the loss and bounces from
    side to side. Shrinking the steps lets it settle in.
    """
    if schedule == "constant":
        return peak_lr
    if schedule != "cosine":
        raise ValueError(f"unknown schedule {schedule!r}, expected one of {SCHEDULES}")
    if step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps
    decay_steps = max(1, total_steps - warmup_steps - 1)
    progress = min(1.0, (step - warmup_steps) / decay_steps)  # 0 at the start of the decay, 1 at the end
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))  # 1 -> 0
    min_lr = min_lr_ratio * peak_lr
    return min_lr + (peak_lr - min_lr) * cosine


def clip_gradients(parameters: Iterable[torch.nn.Parameter], max_norm: float) -> float:
    """Shrink all gradients together if their combined length is above max_norm. Return the length before clipping.

    Think of every gradient number in the model as one long vector. Its
    length is sqrt(sum of every gradient number squared). If that length is
    above max_norm, every gradient is multiplied by the same factor,
    max_norm / length, so the length comes out exactly max_norm.

    All gradients are scaled by the same factor, so the direction of the
    step doesn't change. Only its size is capped. That stops one unusual
    batch with a huge gradient from making a huge jump.

    This does the same as torch.nn.utils.clip_grad_norm_.
    """
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return 0.0
    total_norm = torch.sqrt(sum((g.detach() ** 2).sum() for g in grads))
    if total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-6)
        for g in grads:
            g.mul_(scale)
    return total_norm.item()

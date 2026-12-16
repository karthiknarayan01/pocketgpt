"""Saving a training run to disk and picking it up again.

A checkpoint holds everything needed to continue as if nothing happened:

    model       every weight (model.state_dict())
    optimizer   AdamW's running averages for every weight, plus its settings
    step        how many training steps are done
    config      the settings the model was built with, so it can be rebuilt
    best_val    the best quick validation loss so far

AdamW's state matters for resuming. It keeps two running averages per weight
(how big and in which direction that weight's gradients have been). Starting
again without them would make the first steps after a resume behave like the
first steps of a brand-new run.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from torch import nn


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    step: int,
    config: dict[str, Any],
    best_val: float,
) -> None:
    """Write a checkpoint to `path` without ever leaving a half-written file there.

    The file is written to `path` + ".tmp" first and then renamed over
    `path`. A rename within one folder is atomic: anyone reading `path`
    sees either the old checkpoint or the new one, never a mix. So if the
    machine dies in the middle of saving, the last good checkpoint is still
    there.

    `optimizer` can be None for a model that won't be trained any more,
    like an int8 copy. Then the file holds no optimizer state.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": None if optimizer is None else optimizer.state_dict(),
            "step": step,
            "config": config,
            "best_val": best_val,
        },
        tmp,
    )
    os.replace(tmp, path)


def load_checkpoint(path: str | Path, device: torch.device) -> dict[str, Any]:
    """Read a checkpoint written by save_checkpoint.

    `map_location` puts every tensor on `device` while loading. That lets a
    checkpoint saved on the Mac's GPU be loaded on a CPU, or the other way
    round.
    """
    return torch.load(path, map_location=device, weights_only=False)

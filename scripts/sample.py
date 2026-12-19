"""Load a saved model and write text with it.

    python scripts/sample.py --checkpoint runs/12m/best.pt
    python scripts/sample.py --checkpoint runs/12m/best.pt --prompt "*MOT:	" --tokens 500 --temperature 0.8

Only the weights and the settings are read from the checkpoint. The
optimizer's state in the same file is skipped.
"""

from __future__ import annotations

import argparse

import torch
from torch import nn

from scripts.train import build_model, pick_device
from pocketgpt.checkpoint import load_checkpoint
from pocketgpt.generate import write_text
from pocketgpt.quantize import quantize_model
from pocketgpt.tokenizer import tokenizer_from_dict


def main() -> None:
    """Load the model, then print one sample per --samples."""
    args = parse_args()
    device = pick_device()
    model, context_length, tokenizer = load_model(args.checkpoint, device)
    print(f"loaded {args.checkpoint}: {sum(p.numel() for p in model.parameters()):,} parameters on {device}")

    for i in range(args.samples):
        print(f"--- sample {i + 1} ---")
        print(
            write_text(
                model, tokenizer, args.prompt, args.tokens, device, args.temperature, context_length, args.kv_cache
            )
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="a .pt file saved by scripts/train.py")
    parser.add_argument("--prompt", default="\n", help="text to start from")
    parser.add_argument("--tokens", type=int, default=300, help="how many tokens to write")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument(
        "--kv-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="keep keys and values between steps (--no-kv-cache reruns the whole window every step)",
    )
    return parser.parse_args()


def load_model(path: str, device: torch.device) -> tuple[nn.Module, int, object]:
    """Rebuild the model and its tokenizer from a checkpoint, fill in the weights, and switch to eval mode.

    A state_dict is only a table of named tensors. It doesn't say what kind
    of model they belong to. So we first build an empty model with the same
    settings the training run used, then copy the saved tensors into it by
    name. eval() turns off dropout.

    The tokenizer is rebuilt from what the checkpoint saved, so the
    original tokenizer file isn't needed. Checkpoints saved before the
    tokenizer and tied-embedding options existed have neither setting, so
    they fall back to bytes and separate embeddings, which is what they
    were trained with. Checkpoints from the first BPE version saved only
    the merges. An int8 checkpoint says so in its settings.

    Returns the model, its context length (generation needs it) and the
    tokenizer.
    """
    checkpoint = load_checkpoint(path, device)
    config = {"tie_embeddings": False, **checkpoint["config"]}
    settings = argparse.Namespace(**config)
    tokenizer = tokenizer_from_dict(saved_tokenizer(config))
    model = build_model(settings, tokenizer.vocab_size, getattr(tokenizer, "group_sizes", None)).to(device)
    if config.get("quantized"):
        # Swap in the int8 layers first, so the saved int8 numbers have
        # somewhere to go. See scripts/quantize.py.
        quantize_model(model, config["quantized"])
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, settings.context_length, tokenizer


def saved_tokenizer(config: dict) -> dict:
    """The tokenizer's to_dict() from a checkpoint's settings, for every kind of checkpoint saved so far."""
    if "tokenizer_state" in config:
        return config["tokenizer_state"]
    if config.get("tokenizer_merges") is not None:
        return {"type": "bpe", "merges": config["tokenizer_merges"]}
    return {"type": "byte"}


if __name__ == "__main__":
    main()

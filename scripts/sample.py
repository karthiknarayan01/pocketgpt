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
from tinylm.checkpoint import load_checkpoint
from tinylm.generate import generate
from tinylm.bpe import BPETokenizer
from tinylm.tokenizer import ByteTokenizer


def main() -> None:
    """Load the model, then print one sample per --samples."""
    args = parse_args()
    device = pick_device()
    model, context_length, tokenizer = load_model(args.checkpoint, device)
    print(f"loaded {args.checkpoint}: {sum(p.numel() for p in model.parameters()):,} parameters on {device}")

    prompt = torch.tensor([tokenizer.encode(args.prompt)], dtype=torch.long, device=device)
    for i in range(args.samples):
        out = generate(model, prompt, args.tokens, temperature=args.temperature, context_length=context_length)
        print(f"--- sample {i + 1} ---")
        print(tokenizer.decode(out[0].tolist()))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="a .pt file saved by scripts/train.py")
    parser.add_argument("--prompt", default="\n", help="text to start from")
    parser.add_argument("--tokens", type=int, default=300, help="how many bytes to write")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--samples", type=int, default=1)
    return parser.parse_args()


def load_model(path: str, device: torch.device) -> tuple[nn.Module, int, ByteTokenizer | BPETokenizer]:
    """Rebuild the model and its tokenizer from a checkpoint, fill in the weights, and switch to eval mode.

    A state_dict is only a table of named tensors. It doesn't say what kind
    of model they belong to. So we first build an empty model with the same
    settings the training run used, then copy the saved tensors into it by
    name. eval() turns off dropout.

    The tokenizer comes from the merges saved in the checkpoint, so the
    original tokenizer file isn't needed. Checkpoints saved before the
    tokenizer and tied-embedding options existed have neither setting, so
    they fall back to bytes and separate embeddings, which is what they
    were trained with.

    Returns the model, its context length (generation needs it) and the
    tokenizer.
    """
    checkpoint = load_checkpoint(path, device)
    config = {"tie_embeddings": False, "tokenizer_merges": None, **checkpoint["config"]}
    settings = argparse.Namespace(**config)
    merges = settings.tokenizer_merges
    tokenizer = ByteTokenizer() if merges is None else BPETokenizer(merges)
    model = build_model(settings, tokenizer.vocab_size).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, settings.context_length, tokenizer


if __name__ == "__main__":
    main()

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
from tinylm.tokenizer import ByteTokenizer


def main() -> None:
    """Load the model, then print one sample per --samples."""
    args = parse_args()
    device = pick_device()
    tokenizer = ByteTokenizer()
    model, context_length = load_model(args.checkpoint, device, tokenizer.vocab_size)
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


def load_model(path: str, device: torch.device, vocab_size: int) -> tuple[nn.Module, int]:
    """Rebuild the model from a checkpoint's settings, fill in its weights, and switch it to eval mode.

    A state_dict is only a table of named tensors. It doesn't say what kind
    of model they belong to. So we first build an empty model with the same
    settings the training run used, then copy the saved tensors into it by
    name. eval() turns off dropout.

    Returns the model and its context length, which generation needs.
    """
    checkpoint = load_checkpoint(path, device)
    settings = argparse.Namespace(**checkpoint["config"])
    model = build_model(settings, vocab_size).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, settings.context_length


if __name__ == "__main__":
    main()

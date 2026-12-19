"""Time how fast a model writes, with and without the KV cache.

    python scripts/generation_speed.py                                   the 12.7M byte model's shape, random weights
    python scripts/generation_speed.py --checkpoint runs/12m/best.pt     a trained model
    python scripts/generation_speed.py --tokens 1000 --batch-size 8

Speed doesn't depend on what the weights are, so without --checkpoint a
model of the 12.7M run's shape is built with random weights. Both loops
start from the same random seed, and the script also checks that they
write the same tokens inside the first window. Past the window they're
allowed to differ (see pocketgpt/cached_generate.py).
"""

from __future__ import annotations

import argparse
import time

import torch

from scripts.sample import load_model
from scripts.train import pick_device
from pocketgpt.cached_generate import generate_cached
from pocketgpt.cobpe_model import CoBPELanguageModel, generate_rows
from pocketgpt.generate import generate
from pocketgpt.transformer import TransformerLanguageModel


def main() -> None:
    """Build or load the model, time both loops, and print tokens per second."""
    args = parse_args()
    device = pick_device()
    model = build(args, device)
    print(f"model: {sum(p.numel() for p in model.parameters()):,} parameters, window {model.context_length}, on {device}")

    prompt = make_prompt(model, args.batch_size, device)
    plain_out, plain_time = timed(lambda: plain_loop(model, prompt, args.tokens, device), device)
    cached_out, cached_time = timed(lambda: generate_cached(model, prompt, args.tokens, generator=seeded(device)), device)

    new_tokens = args.batch_size * args.tokens
    print(f"without cache: {plain_time:7.2f} s   {new_tokens / plain_time:8.1f} tokens/s")
    print(f"with cache:    {cached_time:7.2f} s   {new_tokens / cached_time:8.1f} tokens/s")
    print(f"speed-up: {plain_time / cached_time:.1f}x")

    same = model.context_length - prompt.shape[1] + 1  # new tokens written before either loop slides or refills
    match = torch.equal(plain_out[:, : prompt.shape[1] + same], cached_out[:, : prompt.shape[1] + same])
    print(f"same tokens inside the first window: {'yes' if match else 'NO'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", help="a .pt file saved by scripts/train.py; random weights if left out")
    parser.add_argument("--tokens", type=int, default=500, help="new positions to write per sequence")
    parser.add_argument("--batch-size", type=int, default=1, help="sequences written side by side")
    return parser.parse_args()


def build(args: argparse.Namespace, device: torch.device) -> torch.nn.Module:
    """The checkpoint's model, or a random model with the 12.7M byte run's shape."""
    if args.checkpoint:
        model, _, _ = load_model(args.checkpoint, device)
        return model
    torch.manual_seed(0)
    model = TransformerLanguageModel(256, 384, 6, 256, num_layers=7)
    return model.to(device).eval()


def make_prompt(model: torch.nn.Module, batch_size: int, device: torch.device) -> torch.Tensor:
    """A short random prompt of 8 positions: ids, or all-plain rows for CoBPE."""
    generator = torch.Generator().manual_seed(0)
    if isinstance(model, CoBPELanguageModel):
        bases = torch.randint(0, model.vocab_size, (batch_size, 8, 1), generator=generator)
        return torch.cat([bases, torch.zeros(batch_size, 8, len(model.group_sizes), dtype=torch.long)], -1).to(device)
    return torch.randint(0, model.vocab_size, (batch_size, 8), generator=generator).to(device)


def plain_loop(model: torch.nn.Module, prompt: torch.Tensor, tokens: int, device: torch.device) -> torch.Tensor:
    """Write with the loop that reruns the whole window every step."""
    if isinstance(model, CoBPELanguageModel):
        return generate_rows(model, prompt, tokens, generator=seeded(device))
    return generate(model, prompt, tokens, generator=seeded(device), context_length=model.context_length)


def seeded(device: torch.device) -> torch.Generator:
    """The same random draws for both loops. The generator has to live where the probabilities are."""
    return torch.Generator(device=device).manual_seed(1)


def timed(run, device: torch.device) -> tuple[torch.Tensor, float]:
    """Run once and return the output and the seconds it took.

    A GPU runs work in the background, so the clock has to wait for it to
    finish before stopping.
    """
    synchronize(device)
    started = time.perf_counter()
    out = run()
    synchronize(device)
    return out, time.perf_counter() - started


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


if __name__ == "__main__":
    main()

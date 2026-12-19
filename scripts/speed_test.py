"""Time training steps for a model size on this machine, before committing to a long run.

    python scripts/speed_test.py                              the 12.7M model
    python scripts/speed_test.py --embedding-dim 256 --num-layers 6

It trains on random tokens, so it needs no data. It prints the parameter
count, seconds per step, tokens per second, memory, and how long a full run
of --total-steps would take at that speed.
"""

from __future__ import annotations

import argparse
import time

import torch

from pocketgpt.transformer import TransformerLanguageModel


def main() -> None:
    """Build the model, run a few warm-up steps, then time --steps real training steps."""
    args = parse_args()
    device = pick_device()
    torch.manual_seed(0)
    model = TransformerLanguageModel(
        256,
        args.embedding_dim,
        args.num_heads,
        args.context_length,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    print(f"device: {device}")
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"batch: {args.batch_size} x {args.context_length} = {args.batch_size * args.context_length:,} tokens")

    # The first steps are slow while the GPU compiles its kernels and sets
    # up memory. They don't count.
    for _ in range(args.warmup_steps):
        train_step(model, optimizer, args, device)
    synchronize(device)

    started = time.perf_counter()
    for _ in range(args.steps):
        train_step(model, optimizer, args, device)
    synchronize(device)
    seconds_per_step = (time.perf_counter() - started) / args.steps

    tokens_per_second = args.batch_size * args.context_length / seconds_per_step
    print(f"seconds per step: {seconds_per_step:.3f}")
    print(f"tokens per second: {tokens_per_second:,.0f}")
    if device.type == "mps":
        print(f"GPU memory in use: {torch.mps.driver_allocated_memory() / 2**30:.2f} GB")
    hours = seconds_per_step * args.total_steps / 3600
    print(f"{args.total_steps:,} steps would take about {hours:.1f} hours, not counting the checks along the way")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embedding-dim", type=int, default=384)
    parser.add_argument("--num-layers", type=int, default=7)
    parser.add_argument("--num-heads", type=int, default=6)
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--steps", type=int, default=30, help="steps to time")
    parser.add_argument("--warmup-steps", type=int, default=5, help="untimed steps first")
    parser.add_argument("--total-steps", type=int, default=66_000, help="length of the real run, for the estimate")
    return parser.parse_args()


def pick_device() -> torch.device:
    """Use a GPU if there is one (CUDA, or MPS on a Mac). Otherwise use the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_step(model, optimizer, args: argparse.Namespace, device: torch.device) -> None:
    """One forward and backward pass on random tokens, then one optimizer step."""
    x = torch.randint(0, 256, (args.batch_size, args.context_length), device=device)
    y = torch.randint(0, 256, (args.batch_size, args.context_length), device=device)
    _, loss = model(x, y)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


def synchronize(device: torch.device) -> None:
    """Wait until the GPU has really finished.

    GPU work is queued, and Python moves on before it's done. Without
    waiting, the timer would measure how fast work gets queued, not how
    fast it gets done.
    """
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


if __name__ == "__main__":
    main()

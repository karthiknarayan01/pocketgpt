"""Train the bigram model on a text file and print a sample.

    python scripts/train_bigram.py --data path/to/corpus.txt
"""

from __future__ import annotations

import argparse
import math

import torch

from tinylm.bigram import BigramLanguageModel
from tinylm.data import load_token_ids, sample_batch, split_train_val
from tinylm.generate import generate
from tinylm.tokenizer import ByteTokenizer


def main() -> None:
    """Read the arguments, train the model, then print a sample from it."""
    args = parse_args()
    torch.manual_seed(args.seed)
    device = pick_device()
    tokenizer = ByteTokenizer()

    token_ids = load_token_ids(args.data, tokenizer)
    train_ids, val_ids = split_train_val(token_ids, args.val_fraction)
    print(f"corpus: {len(token_ids):,} tokens ({len(train_ids):,} train / {len(val_ids):,} val)")

    model = BigramLanguageModel(tokenizer.vocab_size, args.embedding_dim).to(device)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"loss of a uniform guess, ln({tokenizer.vocab_size}) = {math.log(tokenizer.vocab_size):.3f}")

    train(model, train_ids, val_ids, args, device)

    prompt = torch.tensor([tokenizer.encode(args.prompt)], dtype=torch.long, device=device)
    out = generate(model, prompt, args.sample_tokens, temperature=args.temperature)
    print("--- sample ---")
    print(tokenizer.decode(out[0].tolist()))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="UTF-8 text file to train on")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--context-length", type=int, default=64)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--eval-batches", type=int, default=50)
    parser.add_argument("--sample-tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--prompt", default="\n")
    parser.add_argument("--seed", type=int, default=1337)
    return parser.parse_args()


def pick_device() -> torch.device:
    """Use a GPU if there is one (CUDA, or MPS on a Mac). Otherwise use the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train(
    model: BigramLanguageModel,
    train_ids: torch.Tensor,
    val_ids: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    """Run `args.steps` steps of gradient descent with AdamW.

    Each step does five things:
        1. Pick a random batch of windows.
        2. Run the model forward and get the average loss over all B*T
           positions.
        3. Clear the old gradients. PyTorch adds new gradients on top of
           whatever is already in .grad, so we clear them every step.
        4. Run backward. This gives the gradient of the loss for every
           weight.
        5. Let the optimizer move each weight a little against its gradient.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    for step in range(args.steps + 1):
        if step % args.eval_interval == 0:
            losses = estimate_loss(model, train_ids, val_ids, args, device)
            print(f"step {step:5d}  train {losses['train']:.3f}  val {losses['val']:.3f}")
        if step == args.steps:
            break
        x, y = sample_batch(train_ids, args.batch_size, args.context_length)
        _, loss = model(x.to(device), y.to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()


@torch.no_grad()
def estimate_loss(
    model: BigramLanguageModel,
    train_ids: torch.Tensor,
    val_ids: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, float]:
    """Average the loss over `args.eval_batches` random batches from each split.

    The loss of one batch jumps around depending on which windows we happened
    to pick. So we print the average over many batches. `no_grad` tells
    PyTorch not to keep track of anything for backward, since we aren't
    training here.
    """
    model.eval()
    result = {}
    for name, ids in (("train", train_ids), ("val", val_ids)):
        total = 0.0
        for _ in range(args.eval_batches):
            x, y = sample_batch(ids, args.batch_size, args.context_length)
            _, loss = model(x.to(device), y.to(device))
            total += loss.item()
        result[name] = total / args.eval_batches
    model.train()
    return result


if __name__ == "__main__":
    main()

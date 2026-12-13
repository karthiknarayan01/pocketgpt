"""Train the bigram model on a text file and print a sample.

    python scripts/train_bigram.py --data path/to/corpus.txt
    python scripts/train_bigram.py --data train.txt --val-data dev.txt
"""

from __future__ import annotations

import argparse
import math
import time

import torch

from tinylm.bigram import BigramLanguageModel
from tinylm.data import load_token_ids, sample_batch, split_train_val
from tinylm.generate import generate
from tinylm.tokenizer import ByteTokenizer


def main() -> None:
    """Read the arguments, train the model, score it on the whole validation set, then print a sample."""
    args = parse_args()
    torch.manual_seed(args.seed)
    device = pick_device()
    tokenizer = ByteTokenizer()

    train_ids, val_ids = load_splits(args, tokenizer)
    print(f"train: {len(train_ids):,} tokens   val: {len(val_ids):,} tokens")

    model = BigramLanguageModel(tokenizer.vocab_size, args.embedding_dim).to(device)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"loss of a uniform guess, ln({tokenizer.vocab_size}) = {math.log(tokenizer.vocab_size):.3f}")

    started = time.perf_counter()
    train(model, train_ids, val_ids, args, device)
    print(f"training time: {time.perf_counter() - started:.1f} s on {device}")

    final = evaluate_every_position(model, val_ids, device)
    print(f"full validation set: loss {final['loss']:.3f}  accuracy {final['accuracy']:.1%}")

    prompt = torch.tensor([tokenizer.encode(args.prompt)], dtype=torch.long, device=device)
    out = generate(model, prompt, args.sample_tokens, temperature=args.temperature)
    print("--- sample ---")
    print(tokenizer.decode(out[0].tolist()))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="UTF-8 text file to train on")
    parser.add_argument(
        "--val-data",
        help="separate UTF-8 text file to validate on. Without it, the last --val-fraction of --data is used.",
    )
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


def load_splits(args: argparse.Namespace, tokenizer: ByteTokenizer) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (train_ids, val_ids).

    If a separate validation file is given, all of --data is used for
    training. Otherwise --data is cut in two with split_train_val.
    """
    token_ids = load_token_ids(args.data, tokenizer)
    if args.val_data is None:
        return split_train_val(token_ids, args.val_fraction)
    return token_ids, load_token_ids(args.val_data, tokenizer)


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
            print(
                f"step {step:5d}  train loss {losses['train_loss']:.3f}  "
                f"val loss {losses['val_loss']:.3f}  val accuracy {losses['val_accuracy']:.1%}"
            )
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
    """Average the loss and accuracy over `args.eval_batches` random batches from each split.

    This is the quick check we print during training. The loss of one batch
    jumps around depending on which windows we happened to pick, so we
    average over many batches. Accuracy is how often the model's top-scoring
    token is the real next token. `no_grad` tells PyTorch not to keep track
    of anything for backward, since we aren't training here.
    """
    model.eval()
    result = {}
    for name, ids in (("train", train_ids), ("val", val_ids)):
        total_loss = 0.0
        total_correct = 0.0
        for _ in range(args.eval_batches):
            x, y = sample_batch(ids, args.batch_size, args.context_length)
            x, y = x.to(device), y.to(device)
            logits, loss = model(x, y)
            total_loss += loss.item()
            total_correct += (logits.argmax(dim=-1) == y).float().mean().item()
        result[f"{name}_loss"] = total_loss / args.eval_batches
        result[f"{name}_accuracy"] = total_correct / args.eval_batches
    model.train()
    return result


@torch.no_grad()
def evaluate_every_position(
    model: BigramLanguageModel, ids: torch.Tensor, device: torch.device, chunk_size: int = 1_000_000
) -> dict[str, float]:
    """Loss and accuracy over every next-token prediction in `ids`, not a random sample.

    This is the number we report. A text of N tokens has N - 1 predictions
    to score. We feed it in chunks so the (chunk, 256) score matrix fits in
    memory. Each chunk ends one token early because its last token has no
    next token inside the chunk. The next chunk starts on that token, so no
    prediction is skipped or scored twice.

    This only works for a model whose guess depends on the current token
    alone. A model that reads earlier tokens would need its full context at
    every chunk boundary.
    """
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total = len(ids) - 1
    for start in range(0, total, chunk_size):
        x = ids[start : start + chunk_size][None, :].to(device)
        y = ids[start + 1 : start + chunk_size + 1][None, :].to(device)
        x = x[:, : y.shape[1]]
        logits, loss = model(x, y)
        total_loss += loss.item() * y.numel()
        total_correct += (logits.argmax(dim=-1) == y).sum().item()
    model.train()
    return {"loss": total_loss / total, "accuracy": total_correct / total}


if __name__ == "__main__":
    main()

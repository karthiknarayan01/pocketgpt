"""Train a model on a text file, score it on the whole validation set, and print a sample.

    python scripts/train.py --model bigram --data path/to/corpus.txt
    python scripts/train.py --model transformer --data train.txt --val-data dev.txt
    python scripts/train.py ... --checkpoint-dir runs/12m            save as it goes
    python scripts/train.py ... --resume runs/12m/latest.pt          carry on from a save
"""

from __future__ import annotations

import argparse
import math
import time

import torch
from torch import nn

from pocketgpt.bigram import BigramLanguageModel
from pocketgpt.checkpoint import load_checkpoint, save_checkpoint
from pocketgpt.cobpe_model import CoBPELanguageModel
from pocketgpt.data import load_token_ids, position_byte_lengths, sample_batch, split_train_val
from pocketgpt.generate import write_text
from pocketgpt.feed_forward import ACTIVATIONS
from pocketgpt.layer_norm import NORM_PLACEMENTS
from pocketgpt.positions import POSITION_KINDS
from pocketgpt.tokenizer import load_tokenizer
from pocketgpt.training import SCHEDULES, clip_gradients, learning_rate_at
from pocketgpt.transformer import TransformerLanguageModel


def main() -> None:
    """Read the arguments, train the model, score it on the whole validation set, then print a sample."""
    args = parse_args()
    torch.manual_seed(args.seed)
    device = pick_device()
    tokenizer = load_tokenizer(args.tokenizer)
    # Saved in every checkpoint, so the model can be loaded later without the
    # original tokenizer file.
    args.tokenizer_state = tokenizer.to_dict()

    train_ids, val_ids = load_splits(args, tokenizer)
    print(f"train: {len(train_ids):,} positions   val: {len(val_ids):,} positions")

    model = build_model(args, tokenizer.vocab_size, getattr(tokenizer, "group_sizes", None)).to(device)
    resume_from = None
    if args.resume:
        resume_from = load_checkpoint(args.resume, device)
        model.load_state_dict(resume_from["model"])
        print(f"resuming from {args.resume} at step {resume_from['step']:,}")
    label = (
        args.model
        if args.model == "bigram"
        else (
            f"{args.model} ({args.num_layers} layers, {args.num_heads} heads, {args.position} positions, "
            f"feed-forward {args.feed_forward}, residual {'on' if args.residual else 'off'}, norm {args.norm}, "
            f"dropout {args.dropout}, {'tied' if args.tie_embeddings else 'separate'} embeddings)"
        )
    )
    print(f"model: {label}   parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"tokenizer: {args.tokenizer} ({args.tokenizer_state['type']}), {tokenizer.vocab_size:,} tokens")
    print(f"loss of a uniform guess, ln({tokenizer.vocab_size}) = {math.log(tokenizer.vocab_size):.3f}", end="")
    if isinstance(model, CoBPELanguageModel):
        print(f", plus ln of each modifier group's size = {uniform_guess_loss(model):.3f} in all", end="")
    print()

    started = time.perf_counter()
    train(model, train_ids, val_ids, args, device, resume_from)
    print(f"training time: {time.perf_counter() - started:.1f} s on {device}")

    # eval mode turns dropout off, so scoring and generation use the whole model.
    model.eval()

    # Scoring the full training set is slow: it's a forward pass over all of
    # it, which can take longer than training. So it's opt-in.
    splits = (("train", train_ids), ("validation", val_ids)) if args.score_train_set else (("validation", val_ids),)
    for name, ids in splits:
        result = evaluate_every_position(
            model, ids, device, args.context_length, position_byte_lengths(tokenizer, ids)
        )
        print(
            f"full {name} set: loss {result['loss']:.3f} per token  {result['bits_per_byte']:.4f} bits per byte  "
            f"accuracy {result['accuracy']:.1%} per token"
        )

    print("--- sample ---")
    print(write_text(model, tokenizer, args.prompt, args.sample_tokens, device, args.temperature, args.context_length))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["bigram", "transformer"], default="transformer")
    parser.add_argument(
        "--tokenizer",
        default="byte",
        help='"byte", or the path of a BPE or CoBPE tokenizer saved by scripts/train_tokenizer.py',
    )
    parser.add_argument(
        "--tie-embeddings", action="store_true", help="use the token embedding matrix as the output layer too"
    )
    parser.add_argument("--data", required=True, help="UTF-8 text file to train on")
    parser.add_argument(
        "--val-data",
        help="separate UTF-8 text file to validate on. Without it, the last --val-fraction of --data is used.",
    )
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--context-length", type=int, default=64)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--num-heads", type=int, default=8, help="attention heads; must divide --embedding-dim")
    parser.add_argument("--num-layers", type=int, default=1, help="how many transformer blocks to stack")
    parser.add_argument(
        "--feed-forward",
        choices=("off", *ACTIVATIONS),
        default="gelu",
        help="activation of the feed-forward layer after attention, or off to leave the layer out",
    )
    parser.add_argument(
        "--residual",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="add each layer's output to x instead of replacing x (--no-residual turns it off)",
    )
    parser.add_argument(
        "--norm",
        choices=NORM_PLACEMENTS,
        default="pre",
        help="where layer norm goes: pre (GPT-2), post (original transformer) or none",
    )
    parser.add_argument(
        "--position", choices=POSITION_KINDS, default="learned", help="how the attention model encodes positions"
    )
    parser.add_argument("--lr", type=float, default=1e-2, help="peak learning rate")
    parser.add_argument("--schedule", choices=SCHEDULES, default="cosine")
    parser.add_argument("--warmup-steps", type=int, default=200, help="steps of linear warm-up (cosine only)")
    parser.add_argument(
        "--min-lr-ratio", type=float, default=0.1, help="the cosine decay ends at this fraction of --lr"
    )
    parser.add_argument(
        "--grad-clip", type=float, default=1.0, help="largest allowed gradient length; 0 turns clipping off"
    )
    parser.add_argument(
        "--score-train-set", action="store_true", help="also score every position of the training set (slow)"
    )
    parser.add_argument("--dropout", type=float, default=0.0, help="dropout fraction during training; 0 turns it off")
    parser.add_argument(
        "--checkpoint-dir", help="save latest.pt at every check and best.pt whenever the quick val loss improves"
    )
    parser.add_argument("--resume", help="checkpoint to continue from; use the same settings as the original run")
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


def load_splits(args: argparse.Namespace, tokenizer) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (train_ids, val_ids).

    If a separate validation file is given, all of --data is used for
    training. Otherwise --data is cut in two with split_train_val.
    """
    token_ids = load_token_ids(args.data, tokenizer)
    if args.val_data is None:
        return split_train_val(token_ids, args.val_fraction)
    return token_ids, load_token_ids(args.val_data, tokenizer)


def build_model(args: argparse.Namespace, vocab_size: int, group_sizes: list[int] | None = None) -> nn.Module:
    """Create the model named by --model. With modifier group sizes, that's the CoBPE version of the transformer."""
    if args.model == "bigram":
        if group_sizes is not None:
            raise ValueError("the bigram model can't read CoBPE positions; use --model transformer")
        return BigramLanguageModel(vocab_size, args.embedding_dim)
    model_class = TransformerLanguageModel
    extra = ()
    if group_sizes is not None:
        model_class = CoBPELanguageModel
        extra = (group_sizes,)
    return model_class(
        vocab_size,
        *extra,
        args.embedding_dim,
        args.num_heads,
        args.context_length,
        num_layers=args.num_layers,
        position=args.position,
        feed_forward=None if args.feed_forward == "off" else args.feed_forward,
        residual=args.residual,
        norm=args.norm,
        dropout=args.dropout,
        tie_embeddings=args.tie_embeddings,
    )


def train(
    model: nn.Module,
    train_ids: torch.Tensor,
    val_ids: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
    resume_from: dict | None = None,
) -> None:
    """Run `args.steps` steps of gradient descent with AdamW, saving checkpoints if asked.

    Each step does seven things:
        1. Set this step's learning rate from the schedule.
        2. Pick a random batch of windows.
        3. Run the model forward and get the average loss over all B*T
           positions.
        4. Clear the old gradients. PyTorch adds new gradients on top of
           whatever is already in .grad, so we clear them every step.
        5. Run backward. This gives the gradient of the loss for every
           weight.
        6. Clip the gradients if their combined length is too big.
        7. Let the optimizer move each weight a little against its gradient.

    At every quick check, if --checkpoint-dir is set, the run is saved to
    latest.pt, and also to best.pt when the quick validation loss is the
    best so far. A resumed run picks up the optimizer state and the step
    count, so the learning-rate schedule carries on where it stopped. The
    random batches after a resume are different ones than the original run
    would have drawn, which doesn't matter for training.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    start_step, best_val = 0, math.inf
    if resume_from is not None:
        optimizer.load_state_dict(resume_from["optimizer"])
        start_step, best_val = resume_from["step"], resume_from["best_val"]
    tokens_per_step = args.batch_size * args.context_length
    clipped_steps = 0
    started = time.perf_counter()
    for step in range(start_step, args.steps + 1):
        if step % args.eval_interval == 0 or step == args.steps:
            losses = estimate_loss(model, train_ids, val_ids, args, device)
            done = step - start_step
            elapsed = time.perf_counter() - started
            left = elapsed / done * (args.steps - step) if done else 0.0
            print(
                f"step {step:6d}  train loss {losses['train_loss']:.3f}  "
                f"val loss {losses['val_loss']:.3f}  val accuracy {losses['val_accuracy']:.1%}  "
                f"elapsed {elapsed / 60:6.1f} min  left {left / 60:6.1f} min",
                flush=True,
            )
            if args.checkpoint_dir and step > start_step:
                config = vars(args)
                if losses["val_loss"] < best_val:
                    best_val = losses["val_loss"]
                    save_checkpoint(f"{args.checkpoint_dir}/best.pt", model, optimizer, step, config, best_val)
                save_checkpoint(f"{args.checkpoint_dir}/latest.pt", model, optimizer, step, config, best_val)
        if step == args.steps:
            break
        lr = learning_rate_at(step, args.steps, args.lr, args.schedule, args.warmup_steps, args.min_lr_ratio)
        for group in optimizer.param_groups:
            group["lr"] = lr
        x, y = sample_batch(train_ids, args.batch_size, args.context_length)
        _, loss = model(x.to(device), y.to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip > 0:
            grad_norm = clip_gradients(model.parameters(), args.grad_clip)
            clipped_steps += grad_norm > args.grad_clip
        optimizer.step()
    if args.grad_clip > 0:
        print(f"gradients clipped on {clipped_steps:,} of {args.steps - start_step:,} steps")
    print(f"tokens seen this session: {(args.steps - start_step) * tokens_per_step:,}")


@torch.no_grad()
def estimate_loss(
    model: nn.Module,
    train_ids: torch.Tensor,
    val_ids: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, float]:
    """Average the loss and accuracy over `args.eval_batches` random batches from each split.

    This is the quick check we print during training. The loss of one batch
    jumps around depending on which windows we happened to pick, so we
    average over many batches. Accuracy is how often the model's top-scoring
    token is the real next token. For CoBPE it's how often the top base is
    the real next base, modifiers aside. `no_grad` tells PyTorch not to
    keep track of anything for backward, since we aren't training here.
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
            total_correct += (logits.argmax(dim=-1) == base_tokens(y)).float().mean().item()
        result[f"{name}_loss"] = total_loss / args.eval_batches
        result[f"{name}_accuracy"] = total_correct / args.eval_batches
    model.train()
    return result


@torch.no_grad()
def evaluate_every_position(
    model: nn.Module,
    ids: torch.Tensor,
    device: torch.device,
    context_length: int,
    position_bytes: torch.Tensor | None = None,
    windows_per_batch: int = 256,
) -> dict[str, float]:
    """Loss and accuracy over every next-token prediction in `ids`, not a random sample.

    Loss per token can't be compared between tokenizers. A BPE token covers
    about 3 bytes, so predicting one is a harder guess than predicting one
    byte, and its loss is naturally higher. `position_bytes[i]` says how
    many bytes position i of `ids` stands for. With it, the total loss is
    also reported as bits per byte: the total loss in bits, divided by the
    bytes of text the targets cover. That number means the same thing for
    any tokenizer.

    `ids` can also be CoBPE rows, (N, 1 + G). Then each window is
    (T, 1 + G), the loss is for whole positions, base and modifiers
    together, and the accuracy is for the base only.

    This is the number we report. A text of N tokens has N - 1 predictions
    to score. We cut the text into windows of `context_length` inputs that
    sit back to back, the same way training windows are built:

        x:  ids[0 : T]      ids[T : 2T]       ...
        y:  ids[1 : T+1]    ids[T+1 : 2T+1]   ...

    Every prediction is scored exactly once. Inside a window, position i can
    only look back at the i tokens before it in that same window. So the
    first prediction of each window gets no earlier context and the last one
    gets T - 1 tokens. That matches what the model sees during training. For
    the bigram model the context doesn't matter at all.

    Whatever is left after the last full window is scored as one shorter
    window.
    """
    model.eval()
    total = len(ids) - 1
    full_windows = total // context_length
    covered = full_windows * context_length
    row_shape = ids.shape[1:]  # () for token ids, (1 + G,) for CoBPE rows
    x_all = ids[:covered].view(full_windows, context_length, *row_shape)
    y_all = ids[1 : covered + 1].view(full_windows, context_length, *row_shape)
    batches = [
        (x_all[i : i + windows_per_batch], y_all[i : i + windows_per_batch])
        for i in range(0, full_windows, windows_per_batch)
    ]
    if covered < total:
        batches.append((ids[covered:total][None, :], ids[covered + 1 :][None, :]))

    total_loss = 0.0
    total_correct = 0
    for x, y in batches:
        x, y = x.long().to(device), y.long().to(device)
        logits, loss = model(x, y)
        base = base_tokens(y)
        total_loss += loss.item() * base.numel()
        total_correct += (logits.argmax(dim=-1) == base).sum().item()
    model.train()
    result = {"loss": total_loss / total, "accuracy": total_correct / total}
    if position_bytes is not None:
        target_bytes = position_bytes[1:].sum().item()  # every position but the first is a target
        result["bits_per_byte"] = total_loss / math.log(2) / target_bytes
    return result


def base_tokens(targets: torch.Tensor) -> torch.Tensor:
    """The token ids to check accuracy against: the targets, or for CoBPE rows their base column."""
    return targets[..., 0] if targets.dim() == 3 else targets


def uniform_guess_loss(model: CoBPELanguageModel) -> float:
    """The loss of a CoBPE model that hasn't learned anything: ln V for the base, plus ln K_g for every group."""
    return math.log(model.vocab_size) + sum(math.log(size) for size in model.group_sizes)


if __name__ == "__main__":
    main()

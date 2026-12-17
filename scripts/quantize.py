"""Turn a trained model's weights into int8, measure what that costs, and save the int8 copy.

    python scripts/quantize.py --checkpoint runs/12m/best.pt --val-data data/babylm_dev.txt \
        --out runs/12m/int8.pt
    python scripts/quantize.py ... --blimp ~/Downloads/babylm_eval/blimp_filtered

Scores the float model, the int8 model with one scale per matrix, and the
int8 model with one scale per row, on the first --positions positions of
the validation text. Prints each one's size and bits per byte, and the
BLiMP average if --blimp is given. Then saves the per-row int8 model, which
sample.py and score_blimp.py load like any other checkpoint.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch

from scripts.sample import load_model
from scripts.train import evaluate_every_position, pick_device
from pocketgpt.blimp import load_pairs, score_pairs
from pocketgpt.checkpoint import load_checkpoint, save_checkpoint
from pocketgpt.data import load_token_ids, position_byte_lengths
from pocketgpt.quantize import model_bytes, quantize_model


def main() -> None:
    """Score the float model and both int8 versions, then save the per-row one."""
    args = parse_args()
    device = pick_device()
    model, context_length, tokenizer = load_model(args.checkpoint, device)
    ids = load_token_ids(args.val_data, tokenizer)[: args.positions + 1]
    position_bytes = position_byte_lengths(tokenizer, ids)
    pairs = load_pairs(args.blimp) if args.blimp else None
    print(f"scoring on the first {len(ids) - 1:,} predictions of {args.val_data} on {device}", flush=True)

    versions = {
        "float32": model,
        "int8, one scale per matrix": quantize_model(copy.deepcopy(model), "tensor"),
        "int8, one scale per row": quantize_model(copy.deepcopy(model), "channel"),
    }
    for name, version in versions.items():
        result = evaluate_every_position(version, ids, device, context_length, position_bytes)
        line = f"{name:28s} {model_bytes(version) / 1e6:7.1f} MB   {result['bits_per_byte']:.4f} bits per byte"
        if pairs is not None:
            blimp = score_pairs(version, pairs, tokenizer, device, context_length)
            line += f"   BLiMP {blimp['average']:.2%}"
        print(line, flush=True)

    config = {**load_checkpoint(args.checkpoint, device)["config"], "quantized": "channel"}
    save_checkpoint(args.out, versions["int8, one scale per row"], None, step=0, config=config, best_val=float("nan"))
    print(f"saved to {args.out} ({Path(args.out).stat().st_size / 1e6:.1f} MB on disk)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="a float .pt file saved by scripts/train.py")
    parser.add_argument("--val-data", required=True, help="UTF-8 text to score on")
    parser.add_argument("--positions", type=int, default=500_000, help="how many predictions to score")
    parser.add_argument("--blimp", help="folder of BLiMP *.jsonl files, to also compare BLiMP scores")
    parser.add_argument("--out", required=True, help="where to save the int8 checkpoint")
    return parser.parse_args()


if __name__ == "__main__":
    main()

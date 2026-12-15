"""Score a saved model on BLiMP, the way BabyLM's evaluation pipeline does.

    python scripts/score_blimp.py --checkpoint runs/12m/best.pt --data ~/Downloads/babylm_eval/blimp_filtered
    python scripts/score_blimp.py --checkpoint runs/12m/best.pt --data .../supplement_filtered --out supplement.json

The folder should hold BLiMP's *.jsonl files, one per paradigm, from the
evaluation_data/full_eval folder of BabyLM's evaluation data. Prints the
accuracy on each paradigm and their average, and can save them as JSON.
"""

from __future__ import annotations

import argparse
import json

from scripts.sample import load_model
from scripts.train import pick_device
from tinylm.blimp import load_pairs, score_pairs
from tinylm.tokenizer import ByteTokenizer


def main() -> None:
    """Load the model and the pairs, score them, and print the results."""
    args = parse_args()
    device = pick_device()
    tokenizer = ByteTokenizer()
    model, context_length = load_model(args.checkpoint, device, tokenizer.vocab_size)
    pairs = load_pairs(args.data)
    print(f"scoring {len(pairs):,} pairs from {args.data} on {device}", flush=True)

    result = score_pairs(model, pairs, tokenizer, device, context_length, args.batch_size)
    for paradigm, accuracy in result["paradigms"].items():
        print(f"{accuracy:7.1%}  {paradigm}")
    print(f"average over {len(result['paradigms'])} paradigms: {result['average']:.2%}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"saved to {args.out}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="a .pt file saved by scripts/train.py")
    parser.add_argument("--data", required=True, help="folder of BLiMP *.jsonl files")
    parser.add_argument("--batch-size", type=int, default=256, help="sentences per forward pass")
    parser.add_argument("--out", help="also save the results to this JSON file")
    return parser.parse_args()


if __name__ == "__main__":
    main()

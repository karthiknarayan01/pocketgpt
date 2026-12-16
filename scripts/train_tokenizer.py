"""Learn a byte-level BPE tokenizer from a text file and save it.

    python scripts/train_tokenizer.py --data data/babylm_strict_small_train.txt \
        --vocab-size 8192 --out tokenizers/bpe_8k.json

Train it on the training text only, never on the dev set. Otherwise the
tokenizer would have seen the text it's later scored on.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from tinylm.bpe import BPETokenizer, train_bpe


def main() -> None:
    """Train the merges, save them, and print how well the result compresses the text."""
    args = parse_args()
    text = Path(args.data).read_text(encoding="utf-8")
    started = time.perf_counter()
    tokenizer = BPETokenizer(train_bpe(text, args.vocab_size))
    print(f"learned {len(tokenizer.merges):,} merges in {time.perf_counter() - started:.0f} s")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(args.out)
    tokens = len(tokenizer.encode(text))
    print(f"saved to {args.out}")
    print(f"{len(text.encode('utf-8')) / tokens:.2f} bytes per token on the training text ({tokens:,} tokens)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="UTF-8 training text")
    parser.add_argument("--vocab-size", type=int, default=8192, help="256 bytes plus this many minus 256 merges")
    parser.add_argument("--out", required=True, help="where to save the tokenizer JSON")
    return parser.parse_args()


if __name__ == "__main__":
    main()

"""Learn a BPE or CoBPE tokenizer from a text file and save it.

    python scripts/train_tokenizer.py --data data/babylm_strict_small_train.txt \
        --vocab-size 8192 --out tokenizers/bpe_babylm_8k.json
    python scripts/train_tokenizer.py --kind cobpe --data data/babylm_strict_small_train.txt \
        --vocab-size 8192 --out tokenizers/cobpe_babylm_8k.json

Train it on the training text only, never on the dev set. Otherwise the
tokenizer would have seen the text it's later scored on.

For CoBPE, --vocab-size is the size of the base vocabulary. The modifiers
come on top of it.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from pocketgpt.bpe import BPETokenizer, train_bpe
from pocketgpt.cobpe import train_cobpe


def main() -> None:
    """Train the tokenizer, save it, and print how well it compresses the text."""
    args = parse_args()
    text = Path(args.data).read_text(encoding="utf-8")
    started = time.perf_counter()
    if args.kind == "bpe":
        tokenizer = BPETokenizer(train_bpe(text, args.vocab_size))
    else:
        tokenizer = train_cobpe(text, args.vocab_size)
    print(f"learned {len(tokenizer.merges):,} merges in {time.perf_counter() - started:.0f} s")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(args.out)
    print(f"saved to {args.out}")
    positions = count_positions(tokenizer, text)
    print(f"{len(text.encode('utf-8')) / positions:.2f} bytes per position on the training text ({positions:,} positions)")


def count_positions(tokenizer, text: str) -> int:
    """How many positions the text takes. CoBPE uses its compact encoding to keep memory down."""
    if hasattr(tokenizer, "encode_flat"):
        return len(tokenizer.encode_flat(text)) // (1 + len(tokenizer.groups))
    return len(tokenizer.encode(text))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kind", choices=("bpe", "cobpe"), default="bpe")
    parser.add_argument("--data", required=True, help="UTF-8 training text")
    parser.add_argument("--vocab-size", type=int, default=8192, help="256 bytes plus this many minus 256 merges")
    parser.add_argument("--out", required=True, help="where to save the tokenizer JSON")
    return parser.parse_args()


if __name__ == "__main__":
    main()

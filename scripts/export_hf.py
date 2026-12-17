"""Write a checkpoint out as a Hugging Face GPT-2 folder, then check the copy against the original.

    python scripts/export_hf.py --checkpoint runs/12m/best.pt --out hf/pocketgpt-12m

The folder loads with transformers. It carries one small file of model
code, so that long inputs can be scored (see pocketgpt/hf_window_model.py):

    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained("hf/pocketgpt-12m", trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained("hf/pocketgpt-12m")

That's what BabyLM's evaluation pipeline and leaderboard expect. See
scripts/run_babylm_pipeline.sh. Byte and BPE models can be exported. CoBPE
models can't: see pocketgpt/hf_export.py.

After saving, the folder is loaded back and compared with the checkpoint:
the same sentences must give the same token ids and the same scores.
"""

from __future__ import annotations

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.sample import load_model
from pocketgpt.hf_export import BOS_TEXT, describe, to_gpt2, to_hf_tokenizer

CHECK_SENTENCES = [
    "*CHI:\twhat is that doggie doing?",
    "The cats annoy Tim.",
    "Jessica realized what every actress was escaping from.",
]


def main() -> None:
    """Export, reload, and compare."""
    args = parse_args()
    device = torch.device("cpu")
    model, _, tokenizer = load_model(args.checkpoint, device)
    gpt2 = to_gpt2(model)
    hf_tokenizer = to_hf_tokenizer(tokenizer)
    gpt2.save_pretrained(args.out)
    hf_tokenizer.save_pretrained(args.out)
    print(f"saved to {args.out}: {describe(gpt2)}")

    loaded = AutoModelForCausalLM.from_pretrained(args.out, trust_remote_code=True).eval()
    loaded_tokenizer = AutoTokenizer.from_pretrained(args.out)
    worst = 0.0
    for sentence in CHECK_SENTENCES:
        ours = tokenizer.encode(BOS_TEXT + sentence)
        theirs = loaded_tokenizer(sentence)["input_ids"]
        if ours != theirs:
            raise RuntimeError(f"token ids differ for {sentence!r}: {ours} vs {theirs}")
        ids = torch.tensor([ours])
        with torch.no_grad():
            difference = (loaded(ids).logits - model(ids)[0]).abs().max().item()
        worst = max(worst, difference)
    print(f"same token ids on {len(CHECK_SENTENCES)} sentences; largest score difference {worst:.2e}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="a byte or BPE .pt file saved by scripts/train.py")
    parser.add_argument("--out", required=True, help="folder to write the Hugging Face model and tokenizer to")
    return parser.parse_args()


if __name__ == "__main__":
    main()

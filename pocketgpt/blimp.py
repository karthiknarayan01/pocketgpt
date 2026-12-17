"""Scoring a model on BLiMP: pairs of sentences where one is grammatical and one isn't.

Each pair differs in one small way:

    good:  The cats annoy Tim.
    bad:   The cats annoys Tim.

The model gets the pair right if it gives the good sentence a higher total
log-probability than the bad one. Nothing is trained for this. It only asks
the model, as it is, which sentence it finds more likely.

The pairs come in 67 files, one per "paradigm" (a single kind of grammar
rule, like subject-verb agreement after a noun phrase). The score is the
accuracy on each paradigm, averaged over the paradigms. So a paradigm with
few pairs counts as much as one with many.

This follows the BabyLM 2025 evaluation pipeline, which the 2026 leaderboard
uses. Its causal-model scoring sums the log-probabilities of a sentence's
tokens at temperature 1, and averages accuracy over paradigms.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from pocketgpt.cobpe_model import CoBPELanguageModel
from pocketgpt.tokenizer import ByteTokenizer

# What the model sees before each sentence. A newline is how every line
# starts in the training text, so the first byte of the sentence gets scored
# like the first byte of any line. Our tokenizer has no special
# start-of-text token.
SENTENCE_PREFIX = "\n"


@dataclass(frozen=True)
class MinimalPair:
    paradigm: str
    good: str
    bad: str


def load_pairs(folder: str | Path) -> list[MinimalPair]:
    """Read every *.jsonl file in `folder`. Each line holds one pair.

    BLiMP lines have "sentence_good", "sentence_bad" and a "UID" naming the
    paradigm. The BLiMP supplement has no UID, so the file name is used.
    """
    pairs = []
    for path in sorted(Path(folder).glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            pairs.append(MinimalPair(row.get("UID", path.stem), row["sentence_good"], row["sentence_bad"]))
    if not pairs:
        raise ValueError(f"no *.jsonl pairs found in {folder}")
    return pairs


@torch.no_grad()
def score_pairs(
    model: nn.Module,
    pairs: list[MinimalPair],
    tokenizer: ByteTokenizer,
    device: torch.device,
    context_length: int,
    batch_size: int = 256,
) -> dict:
    """Score every pair and return per-paradigm accuracies and their average.

    Returns:
        {"average": mean of the paradigm accuracies,
         "paradigms": {paradigm: accuracy},
         "pairs": number of pairs scored}
    """
    model.eval()
    sentences = [p.good for p in pairs] + [p.bad for p in pairs]
    totals = sentence_log_probs(model, sentences, tokenizer, device, context_length, batch_size)
    good_totals, bad_totals = totals[: len(pairs)], totals[len(pairs) :]

    correct: dict[str, int] = defaultdict(int)
    count: dict[str, int] = defaultdict(int)
    for pair, good, bad in zip(pairs, good_totals.tolist(), bad_totals.tolist()):
        count[pair.paradigm] += 1
        correct[pair.paradigm] += good > bad
    paradigms = {name: correct[name] / count[name] for name in sorted(count)}
    return {"average": sum(paradigms.values()) / len(paradigms), "paradigms": paradigms, "pairs": len(pairs)}


def sentence_log_probs(
    model: nn.Module,
    sentences: list[str],
    tokenizer: ByteTokenizer,
    device: torch.device,
    context_length: int,
    batch_size: int,
) -> torch.Tensor:
    """Return each sentence's total log-probability, one number per sentence.

    For a sentence of bytes b1 .. bn after the prefix p:

        total = log P(b1 | p) + log P(b2 | p, b1) + ... + log P(bn | p, b1 .. bn-1)

    One forward pass gives every term at once. The input is p b1 .. bn-1
    and the targets are b1 .. bn, exactly like a training window.

    Sentences in a batch have different lengths, so the short ones are
    padded at the end. The causal mask means padding after a sentence can't
    change the scores of the sentence's own bytes, and a mask leaves the
    padded positions out of the sum.

    The prefix can be more than one token for some tokenizers, so only the
    targets after the prefix's own tokens are counted. And the sentence
    must not merge into the prefix: if a tokenizer joined the newline with
    the sentence's first letters, there'd be no clean line between "what
    we gave the model" and "what we're scoring", so that's an error.
    """
    prefix_ids = tokenizer.encode(SENTENCE_PREFIX)
    first_scored = len(prefix_ids) - 1  # index in the targets of the sentence's first token
    totals = []
    for start in range(0, len(sentences), batch_size):
        encoded = [tokenizer.encode(SENTENCE_PREFIX + s) for s in sentences[start : start + batch_size]]
        for ids, sentence in zip(encoded, sentences[start : start + batch_size]):
            if ids[: len(prefix_ids)] != prefix_ids:
                raise ValueError(f"the tokenizer merged the prefix into the sentence {sentence!r}")
        longest = max(len(ids) for ids in encoded) - 1
        if longest > context_length:
            raise ValueError(f"a sentence needs {longest} positions, but the model only has {context_length}")
        # () for token ids, (1 + G,) for CoBPE rows. Padding is all zeros:
        # base 0 with every modifier "nothing here".
        row_shape = torch.tensor(encoded[0]).shape[1:]
        inputs = torch.zeros(len(encoded), longest, *row_shape, dtype=torch.long)
        targets = torch.zeros(len(encoded), longest, *row_shape, dtype=torch.long)
        mask = torch.zeros(len(encoded), longest)
        for row, ids in enumerate(encoded):
            n = len(ids) - 1
            inputs[row, :n] = torch.tensor(ids[:-1])
            targets[row, :n] = torch.tensor(ids[1:])
            mask[row, first_scored:n] = 1.0
        picked = target_log_probs(model, inputs.to(device), targets.to(device))  # (B, T)
        totals.append((picked * mask.to(device)).sum(dim=1).cpu())
    return torch.cat(totals)


def target_log_probs(model: nn.Module, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """log P(target) at every position. (B, T).

    For a CoBPE model, a target is a whole position, so its log-probability
    is the base's plus every modifier's. The model works that out itself.
    """
    if isinstance(model, CoBPELanguageModel):
        return model.target_log_probs(inputs, targets)
    logits, _ = model(inputs)
    log_probs = F.log_softmax(logits.float(), dim=-1)  # (B, T, V)
    return log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

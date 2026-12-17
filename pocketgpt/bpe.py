"""Byte-level BPE: a tokenizer that learns which byte sequences are common enough to be one token.

The byte tokenizer gives every byte its own token, so "the" is 3 tokens and
a 256-token window holds about 40 English words. BPE (byte-pair encoding)
starts from the same 256 bytes and then repeatedly merges the most common
pair of neighbouring tokens into a new token:

    start:        t h e _ c a t _ s a t
    merge t+h:    th e _ c a t _ s a t
    merge th+e:   the _ c a t _ s a t
    merge a+t:    the _ c at _ s at
    ...

Each merge adds one token to the vocabulary. After 7,936 merges there are
256 + 7,936 = 8,192 tokens, and common words are single tokens. Rare words
fall back to pieces, and any byte can still be written on its own, so there
is never an unknown token.

Before counting pairs, the text is cut into chunks: a word with the space in
front of it, a run of digits, a run of punctuation, or a run of whitespace.
Merges never cross a chunk boundary. That keeps tokens like " the" and
" cat" clean, instead of learning odd tokens like "e c" that happen to be
common across word boundaries. GPT-2 splits text the same way.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

# A contraction ending, a word with an optional leading space, digits,
# punctuation, or whitespace. [^\W\d_] is "a letter in any language" in
# Python's re. The last alternatives make sure every character lands in some
# chunk, so joining the chunks always gives back the original text.
CHUNK_PATTERN = re.compile(
    r"""'(?:s|t|re|ve|m|ll|d)| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+"""
)

BYTE_TOKENS = 256


def split_into_chunks(text: str) -> list[str]:
    """Cut text into the pieces BPE works inside. Joining them gives back the text."""
    return CHUNK_PATTERN.findall(text)


def train_bpe(text: str, vocab_size: int) -> list[tuple[int, int]]:
    """Learn vocab_size - 256 merges from `text` and return them in the order they were learned."""
    return train_bpe_on_chunks(Counter(split_into_chunks(text)), vocab_size)


def train_bpe_on_chunks(chunk_counts: Counter[str], vocab_size: int) -> list[tuple[int, int]]:
    """Learn merges from chunks that are already cut and counted. Merges never cross chunks.

    train_bpe cuts the text with CHUNK_PATTERN first. The CoBPE tokenizer
    cuts it its own way and calls this directly.

    Counting every pair in 54 MB of text after every merge would take hours
    in Python. Two shortcuts make it fast:

    1. Work on distinct chunks, not on the text. " the" might appear
       400,000 times, but it's stored once with a count of 400,000.
    2. Keep the pair counts up to date as merges happen, instead of
       recounting. A merge only changes the chunks that contain the merged
       pair, so only those chunks' pairs are adjusted. `chunks_with_pair`
       records which chunks to look at.

    Ties go to the larger pair of ids, which makes training repeatable.

    Training stops early if every chunk has become a single token, since
    there's nothing left to merge. That only happens on tiny texts.
    """
    if vocab_size <= BYTE_TOKENS:
        raise ValueError(f"vocab_size must be above {BYTE_TOKENS}, got {vocab_size}")
    words = [list(chunk.encode("utf-8")) for chunk in chunk_counts]
    counts = list(chunk_counts.values())

    pair_counts: dict[tuple[int, int], int] = defaultdict(int)
    chunks_with_pair: dict[tuple[int, int], set[int]] = defaultdict(set)
    for index, (word, count) in enumerate(zip(words, counts)):
        for pair in zip(word, word[1:]):
            pair_counts[pair] += count
            chunks_with_pair[pair].add(index)

    merges = []
    for new_id in range(BYTE_TOKENS, vocab_size):
        if not pair_counts:
            break  # every chunk is a single token already
        best = max(pair_counts, key=lambda pair: (pair_counts[pair], pair))
        merges.append(best)
        for index in chunks_with_pair.pop(best):
            old = words[index]
            new = merge_pair(old, best, new_id)
            if new == old:
                continue  # the chunk no longer has this pair after an earlier merge
            for pair in zip(old, old[1:]):
                pair_counts[pair] -= counts[index]
                if pair_counts[pair] <= 0:
                    del pair_counts[pair]
            for pair in zip(new, new[1:]):
                pair_counts[pair] += counts[index]
                chunks_with_pair[pair].add(index)
            words[index] = new
        pair_counts.pop(best, None)
    return merges


def merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every non-overlapping occurrence of `pair` in `ids` with `new_id`, left to right."""
    out = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    """Encode and decode text with a list of learned merges.

    Token ids 0 to 255 are the raw bytes. Token 256 + i is merge i.
    """

    def __init__(self, merges: list[tuple[int, int]]) -> None:
        self.merges = [tuple(pair) for pair in merges]
        # Lower rank = learned earlier = applied first when encoding.
        self.rank = {pair: i for i, pair in enumerate(self.merges)}
        self.token_bytes = [bytes([b]) for b in range(BYTE_TOKENS)]
        for a, b in self.merges:
            self.token_bytes.append(self.token_bytes[a] + self.token_bytes[b])
        self._chunk_cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return BYTE_TOKENS + len(self.merges)

    def encode(self, text: str) -> list[int]:
        """Split into chunks, then encode each chunk.

        Text has far fewer distinct chunks than chunks, so each distinct
        chunk is encoded once and remembered.
        """
        ids = []
        for chunk in split_into_chunks(text):
            cached = self._chunk_cache.get(chunk)
            if cached is None:
                cached = self._encode_chunk(chunk)
                self._chunk_cache[chunk] = cached
            ids.extend(cached)
        return ids

    def decode(self, token_ids: list[int]) -> str:
        """Join the tokens' bytes and read them as UTF-8, like the byte tokenizer does."""
        return b"".join(self.token_bytes[i] for i in token_ids).decode("utf-8", errors="replace")

    def token_byte_lengths(self) -> list[int]:
        """How many bytes of text each token id stands for. Used to report loss per byte."""
        return [len(b) for b in self.token_bytes]

    def save(self, path: str | Path) -> None:
        """Write the merges as JSON. That's all a BPE tokenizer needs to be rebuilt."""
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")

    def to_dict(self) -> dict:
        return {"type": "bpe", "merges": self.merges}

    def _encode_chunk(self, chunk: str) -> list[int]:
        """Apply the merges in the order they were learned, the same way training built them.

        At each step, find the neighbouring pair that was learned earliest
        and merge it everywhere in the chunk. Stop when no neighbouring pair
        is a known merge.
        """
        ids = list(chunk.encode("utf-8"))
        while len(ids) > 1:
            pairs = set(zip(ids, ids[1:]))
            first = min(pairs, key=lambda pair: self.rank.get(pair, float("inf")))
            if first not in self.rank:
                break
            ids = merge_pair(ids, first, BYTE_TOKENS + self.rank[first])
        return ids


def load_bpe(path: str | Path) -> BPETokenizer:
    """Read a tokenizer saved with BPETokenizer.save."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("type") != "bpe":
        raise ValueError(f"{path} is not a BPE tokenizer file")
    return BPETokenizer(data["merges"])

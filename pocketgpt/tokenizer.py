"""Turning text into integers and back.

A neural network only works with numbers. So before anything else we cut the
text into small pieces called tokens and give each piece a number. The full
set of numbers a token can have is called the vocabulary.

Here we use the simplest scheme that works for any text. Each token is one
byte of the text's UTF-8 encoding. Every string in every language is just a
list of bytes. A byte can only be 0 to 255, so the vocabulary has exactly 256
entries and we never meet a token we don't know.

The downside is that text gets long. An English letter is one byte. But "é"
is two bytes (195, 169) and "漢" is three (230, 188, 162). The model has to
learn by itself that some bytes are only pieces of a bigger character.
"""

from __future__ import annotations

import json
from pathlib import Path

from pocketgpt.bpe import BPETokenizer
from pocketgpt.cobpe import load_cobpe

BYTE_VOCAB_SIZE = 256


class ByteTokenizer:
    """Turns text into UTF-8 byte ids (0 to 255) and back."""

    vocab_size: int = BYTE_VOCAB_SIZE

    def encode(self, text: str) -> list[int]:
        """Return the UTF-8 bytes of `text` as a list of ints from 0 to 255."""
        return list(text.encode("utf-8"))

    def decode(self, token_ids: list[int]) -> str:
        """Turn byte ids back into text.

        The model picks one byte at a time. So it can produce a broken
        character, like the first byte of "é" with nothing after it. With
        `errors="replace"` that byte prints as "�" instead of crashing.
        This way we can always print what a half-trained model writes.
        """
        return bytes(token_ids).decode("utf-8", errors="replace")

    def token_byte_lengths(self) -> list[int]:
        """How many bytes of text each token id stands for. Always 1 here."""
        return [1] * self.vocab_size

    def to_dict(self) -> dict:
        return {"type": "byte"}


def load_tokenizer(spec: str):
    """Return the byte tokenizer for "byte". Otherwise read the tokenizer file at path `spec`."""
    if spec == "byte":
        return ByteTokenizer()
    return tokenizer_from_dict(json.loads(Path(spec).read_text(encoding="utf-8")))


def tokenizer_from_dict(data: dict):
    """Rebuild a tokenizer from its to_dict(). The "type" says which kind: "byte", "bpe" or "cobpe".

    Tokenizer files hold exactly this dict, and so do checkpoints, so a
    model can be loaded without its tokenizer file.
    """
    kind = data.get("type")
    if kind == "byte":
        return ByteTokenizer()
    if kind == "bpe":
        return BPETokenizer(data["merges"])
    if kind == "cobpe":
        return load_cobpe(data)
    raise ValueError(f"unknown tokenizer type {kind!r}")

"""Turning text into integers and back.

A neural network can only do arithmetic on numbers, so the very first step of
any language model is to cut text into pieces ("tokens") and give each piece an
integer id. The set of all possible ids is the vocabulary.

This module uses the simplest scheme that works for any text at all: the token
is a single byte of the UTF-8 encoding. Every string, in any language, is a
sequence of bytes, and a byte can only take 256 values, so the vocabulary is
fixed at 256 and there is never an "unknown" token.

The price is length. English letters are one byte each, but "é" is two bytes
(195, 169) and "漢" is three (230, 188, 162). The model has to learn that some
bytes only make sense as parts of a longer character, and every sentence turns
into more tokens than it would with a word-level vocabulary.
"""

from __future__ import annotations

BYTE_VOCAB_SIZE = 256


class ByteTokenizer:
    """Maps text to UTF-8 byte ids (0..255) and back."""

    vocab_size: int = BYTE_VOCAB_SIZE

    def encode(self, text: str) -> list[int]:
        """Return the UTF-8 bytes of `text` as a list of ints in [0, 255]."""
        return list(text.encode("utf-8"))

    def decode(self, token_ids: list[int]) -> str:
        """Turn byte ids back into text.

        A model that samples one byte at a time can produce a sequence that is
        not valid UTF-8, for example the first byte of "é" without the second.
        `errors="replace"` turns such broken pieces into the replacement
        character "�" instead of raising, so a half-trained model's output
        can always be printed.
        """
        return bytes(token_ids).decode("utf-8", errors="replace")

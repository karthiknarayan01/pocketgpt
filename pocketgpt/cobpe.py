"""CoBPE: one token for a word together with the little words and marks around it.

BPE spends a position on every "the", "in", comma and capital letter:

    BPE:    " On" | " the" | " table" | "."           4 positions

CoBPE (Reif, Kaplan and Schwartz, "More Than Words", COLM 2026) puts all of
that on the word it belongs to. The word is the base token, and the rest
becomes modifiers, which are small labels attached to the base:

    CoBPE:  "table"  + space before + preposition "on" (capitalized)
                     + determiner "the" + suffix "."   1 position

A position is one base token plus one value from each of 8 modifier groups:

    group                   values
    space                   none, " "
    prefix_punctuation      none, '"', "(", ...
    preposition             none, by at of to in on with for from
    preposition_cap         no, yes
    determiner              none, the a an my your his her our their its
    determiner_cap          no, yes
    base_cap                no, yes
    suffix_punctuation      none, ".", ",", "?", "'s", '."', ...

Value 0 of every group means "nothing here". A plain BPE token is a
position whose modifiers are all 0.

A position turns back into text in one fixed order:

    space, prefix punctuation, preposition + " ", determiner + " ",
    base (capitalized if base_cap), suffix punctuation

The base vocabulary is a normal BPE vocabulary. It's learned on the bases
only: words with a capital first letter are counted in lower case, and the
words and marks that got attached aren't counted. So "The", "the" and
"THE" don't need three entries, and the vocabulary has room for more real
words. A word that BPE splits into pieces gets its front modifiers on the
first piece and its suffix on the last piece.

The paper's 8 groups are kept as they are. One change: CHILDES text is full
of contractions, so the suffix list also has the endings 't 're 've 'll 'd
'm next to the possessive 's. And the paper looks for these patterns in
BPE tokens. Here they're found in the text with one regular expression,
which is easier to read and gives the same compound tokens.

Attaching is purely local, like in the paper. There's no parser. "that" in
"I know that he left" isn't attached anyway, because "that" isn't one of
the 10 determiners. But "her" in "I saw her dog" and in "I saw her" are
treated alike: the first attaches to "dog", the second has nothing after
it to attach to, so it stays a plain token.
"""

from __future__ import annotations

import json
import re
from array import array
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from pocketgpt.bpe import BPETokenizer, train_bpe_on_chunks

PREPOSITIONS = ("by", "at", "of", "to", "in", "on", "with", "for", "from")
DETERMINERS = ("the", "a", "an", "my", "your", "his", "her", "our", "their", "its")
PREFIX_PUNCTUATION = ('"', "'", "(", "[", "{", "`", "“", "‘", '("', "('", '"(', "'(")
SUFFIX_PUNCTUATION = (
    # single marks
    ".", ",", "!", "?", ";", ":", '"', "'", ")", "]", "}", "”", "’", "-",
    # possessive and contraction endings
    "'s", "’s", "'t", "'re", "'ve", "'ll", "'d", "'m",
    # common runs
    "...", "..", "?!", "!?", "!!", "??",
    '."', ',"', '?"', '!"', ".'", ",'", "?'", "!'", "'.", "',", '".', '",',
    ".”", ",”", "?”", "!”", ".)", ").", "),", ")?",
)  # fmt: skip

FLAG = ("", "yes")


@dataclass(frozen=True)
class ModifierGroup:
    """One modifier group: its name and its values. values[0] is always "nothing here"."""

    name: str
    values: tuple[str, ...]


def default_groups() -> list[ModifierGroup]:
    """The paper's 8 groups, in the order they're rendered."""
    return [
        ModifierGroup("space", ("", " ")),
        ModifierGroup("prefix_punctuation", ("", *PREFIX_PUNCTUATION)),
        ModifierGroup("preposition", ("", *PREPOSITIONS)),
        ModifierGroup("preposition_cap", FLAG),
        ModifierGroup("determiner", ("", *DETERMINERS)),
        ModifierGroup("determiner_cap", FLAG),
        ModifierGroup("base_cap", FLAG),
        ModifierGroup("suffix_punctuation", ("", *SUFFIX_PUNCTUATION)),
    ]


# Position of each group in a row. A row is [base, space, prefix, ...], so
# group g is at row[1 + g].
SPACE, PREFIX, PREP, PREP_CAP, DET, DET_CAP, BASE_CAP, SUFFIX = range(8)
GROUP_NAMES = tuple(group.name for group in default_groups())


@dataclass(frozen=True)
class Piece:
    """What the cutting step finds before BPE runs: one base string and the modifiers around it.

    `modifiers` holds a value index for each group. The base is the word
    with its first letter lowered when base_cap is set.
    """

    base: str
    modifiers: tuple[int, ...]


def build_pattern(groups: list[ModifierGroup]) -> re.Pattern[str]:
    """A regular expression for one compound or one plain piece of text.

    A compound is, in this order, each part but the word optional:

        " "  prefix-punctuation  preposition " "  determiner " "  word  suffix-punctuation

    A preposition and a determiner can be in lower case or capitalized
    ("in", "In"), never all caps. A suffix can't be followed straight away
    by a letter. That keeps "'" in "rock'n'roll" from being read as a
    suffix of "rock".

    Anything else is one plain piece: an optional single space, then a run
    of digits, or a single character of whitespace or punctuation.

    Every character of any text is matched by one of the two. Python tries
    the compound first, so a word always gets the chance to collect what's
    in front of it.
    """
    by_name = {group.name: group.values[1:] for group in groups}

    def alternatives(values, capitalized=False) -> str:
        options = set(values)
        if capitalized:
            options |= {v.capitalize() for v in values}
        return "|".join(re.escape(v) for v in sorted(options, key=len, reverse=True))

    letters = r"[^\W\d_]+"
    compound = (
        rf"(?P<space> )?"
        rf"(?P<prefix>{alternatives(by_name['prefix_punctuation'])})?"
        rf"(?:(?P<prep>{alternatives(by_name['preposition'], capitalized=True)}) )?"
        rf"(?:(?P<det>{alternatives(by_name['determiner'], capitalized=True)}) )?"
        rf"(?P<word>{letters})"
        rf"(?:(?P<suffix>{alternatives(by_name['suffix_punctuation'])})(?![^\W\d_]))?"
    )
    plain = r"(?P<plain_space> )?(?P<plain>\d+|\s|[^\s\w]|_)"
    return re.compile(f"{compound}|{plain}")


class CoBPETokenizer:
    """Turns text into rows of [base, m_1 .. m_8] and back.

    `encode` returns one row per position. Every other tokenizer here
    returns one id per position, so torch.tensor turns its output into a
    (N,) tensor. This one gives a (N, 9) tensor: column 0 is the base
    token, columns 1 to 8 are the modifier groups.

    Args:
        merges: the base vocabulary's BPE merges.
        groups: the modifier groups. The defaults are the paper's.
    """

    def __init__(self, merges: list[tuple[int, int]], groups: list[ModifierGroup] | None = None) -> None:
        self.groups = groups or default_groups()
        if tuple(group.name for group in self.groups) != GROUP_NAMES:
            raise ValueError(f"the groups must be {GROUP_NAMES}, in that order")
        self.base = BPETokenizer(merges)
        self.pattern = build_pattern(self.groups)
        self._value_index = [{value: i for i, value in enumerate(group.values)} for group in self.groups]
        self._value_bytes = [[value.encode("utf-8") for value in group.values] for group in self.groups]
        self._base_cache: dict[str, list[int]] = {}

    @property
    def merges(self) -> list[tuple[int, int]]:
        return self.base.merges

    @property
    def vocab_size(self) -> int:
        """How many base tokens there are. The modifiers come on top of this."""
        return self.base.vocab_size

    @property
    def group_sizes(self) -> list[int]:
        """How many values each modifier group has, "nothing here" included."""
        return [len(group.values) for group in self.groups]

    def encode(self, text: str) -> list[list[int]]:
        """Return one row [base, m_1 .. m_8] per position."""
        return list(self.iter_rows(text))

    def encode_flat(self, text: str) -> array:
        """The same rows as encode, one after another in a flat array of 16-bit numbers.

        A Python list of lists costs well over 100 bytes per position. A
        training text has about 14 million positions, so that's gigabytes.
        Here a position is 9 numbers of 2 bytes each. 16 bits is enough as
        long as there are fewer than 65,536 base tokens.
        """
        if self.vocab_size > 1 << 16:
            raise ValueError(f"encode_flat needs fewer than 65,536 base tokens, got {self.vocab_size:,}")
        flat = array("H")
        for row in self.iter_rows(text):
            flat.extend(row)
        return flat

    def iter_rows(self, text: str) -> Iterator[list[int]]:
        """Cut the text into pieces, BPE-encode each base, and spread the modifiers over the BPE tokens.

        The first token of a base gets everything that goes in front of the
        word. The last token gets the suffix. Tokens in the middle get no
        modifiers. With one token, it gets all of them.
        """
        for piece in self.pieces(text):
            ids = self._encode_base(piece.base, piece.modifiers[BASE_CAP])
            if ids is None:
                # The capital can't be put back on the first BPE token. See
                # _encode_base. Keep the word as it was written instead.
                modifiers = list(piece.modifiers)
                modifiers[BASE_CAP] = 0
                piece = Piece(capitalize_first(piece.base), tuple(modifiers))
                ids = self._encode_base(piece.base, 0)
            front = list(piece.modifiers)
            front[SUFFIX] = 0
            for i, token in enumerate(ids):
                row = [token] + (front if i == 0 else [0] * len(self.groups))
                if i == len(ids) - 1:
                    row[1 + SUFFIX] = piece.modifiers[SUFFIX]
                yield row

    def decode(self, rows: list[list[int]]) -> str:
        """Render every row as bytes, join them, and read them as UTF-8."""
        return b"".join(self.render(row) for row in rows).decode("utf-8", errors="replace")

    def render(self, row: list[int]) -> bytes:
        """The bytes of text one position stands for, in the fixed order from the module docstring.

        A capital flag with no word to go with it is ignored. That can't
        come out of encode, but a model can predict it.
        """
        base, mods = row[0], row[1:]
        values = self._value_bytes
        out = values[SPACE][mods[SPACE]] + values[PREFIX][mods[PREFIX]]
        for word_group, cap_group in ((PREP, PREP_CAP), (DET, DET_CAP)):
            if mods[word_group]:
                word = values[word_group][mods[word_group]]
                out += (word.capitalize() if mods[cap_group] else word) + b" "
        base_bytes = self.base.token_bytes[base]
        if mods[BASE_CAP]:
            base_bytes = capitalize_first_bytes(base_bytes)
        return out + base_bytes + values[SUFFIX][mods[SUFFIX]]

    def position_byte_lengths(self, rows: list[list[int]]) -> list[int]:
        """How many bytes of text each position stands for. Used to report loss per byte."""
        return [len(self.render(row)) for row in rows]

    def byte_length_tables(self) -> tuple[list[int], list[list[int]]]:
        """How many bytes each base token adds, and how many bytes each group value adds.

        A position's length in bytes is its base's number plus one number
        per group. A preposition or determiner also brings the space after
        it. A capital flag adds nothing, since encode only sets it when the
        capital letter takes the same number of bytes. With these tables a
        whole tensor of rows can be measured at once, without rendering
        every position.
        """
        base_lengths = [len(token) for token in self.base.token_bytes]
        group_lengths = []
        for group, values in enumerate(self._value_bytes):
            if group in (PREP_CAP, DET_CAP, BASE_CAP):
                group_lengths.append([0] * len(values))  # a flag, not text
            else:
                trailing_space = 1 if group in (PREP, DET) else 0
                group_lengths.append([len(v) + (trailing_space if v else 0) for v in values])
        return base_lengths, group_lengths

    def pieces(self, text: str) -> Iterator[Piece]:
        """Cut text into bases and the modifiers around them, before any BPE.

        Used both to encode and to learn the base vocabulary, so the
        vocabulary is learned on exactly the strings it will later encode.
        """
        position = 0
        for match in self.pattern.finditer(text):
            if match.start() != position:
                raise AssertionError(f"the pattern skipped {text[position:match.start()]!r}")
            position = match.end()
            yield self._piece_from_match(match)
        if position != len(text):
            raise AssertionError(f"the pattern skipped {text[position:]!r}")

    def save(self, path: str | Path) -> None:
        """Write the merges and the groups as JSON."""
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")

    def to_dict(self) -> dict:
        return {
            "type": "cobpe",
            "merges": self.merges,
            "groups": [{"name": group.name, "values": list(group.values)} for group in self.groups],
        }

    def _piece_from_match(self, match: re.Match[str]) -> Piece:
        """Turn one match of the pattern into a base string and its modifier values."""
        modifiers = [0] * len(self.groups)
        if match["plain"] is not None:
            modifiers[SPACE] = int(match["plain_space"] is not None)
            return Piece(match["plain"], tuple(modifiers))
        index = self._value_index
        modifiers[SPACE] = int(match["space"] is not None)
        if match["prefix"]:
            modifiers[PREFIX] = index[PREFIX][match["prefix"]]
        for name, word_group, cap_group in (("prep", PREP, PREP_CAP), ("det", DET, DET_CAP)):
            if match[name]:
                modifiers[word_group] = index[word_group][match[name].lower()]
                modifiers[cap_group] = int(match[name][0].isupper())
        if match["suffix"]:
            modifiers[SUFFIX] = index[SUFFIX][match["suffix"]]
        word = match["word"]
        if is_capitalized(word):
            modifiers[BASE_CAP] = 1
            word = word[0].lower() + word[1:]
        return Piece(word, tuple(modifiers))

    def _encode_base(self, base: str, capitalized: int) -> list[int] | None:
        """BPE-encode one base string, remembering the result.

        A capital can only be put back if the first BPE token starts with
        the whole first letter. A letter like "é" is two bytes. If those two
        bytes were never merged, the first token holds only half of it, and
        there's no way to capitalize half a letter. Then this returns None,
        and the caller keeps the capital in the word.
        """
        ids = self._base_cache.get(base)
        if ids is None:
            ids = self.base._encode_chunk(base)
            self._base_cache[base] = ids
        if capitalized and not self.base.token_bytes[ids[0]].startswith(base[0].encode("utf-8")):
            return None
        return ids


def is_capitalized(word: str) -> bool:
    """True for "Table" and "I". False for "table", "NASA" and "McDonald".

    Only these words get base_cap. A word with other capitals stays as it
    is, so lowering and raising the first letter must give back the exact
    word. Some letters change length when their case changes, like "ß"
    becoming "SS", so those don't count either.
    """
    first, rest = word[0], word[1:]
    return first.isupper() and rest == rest.lower() and len(first.lower()) == 1 and first.lower().upper() == first


def capitalize_first(text: str) -> str:
    """Raise the first character only. str.capitalize would also lower the rest."""
    return text[0].upper() + text[1:]


def capitalize_first_bytes(token: bytes) -> bytes:
    """Raise the first character of a token's bytes, leaving everything after it alone.

    A token's bytes don't have to be whole UTF-8 text. So this decodes the
    shortest start that is one whole character. If there isn't one, the
    token comes back unchanged.
    """
    for length in range(1, min(4, len(token)) + 1):
        try:
            first = token[:length].decode("utf-8")
        except UnicodeDecodeError:
            continue
        return first.upper().encode("utf-8") + token[length:]
    return token


def train_cobpe(text: str, vocab_size: int, groups: list[ModifierGroup] | None = None) -> CoBPETokenizer:
    """Learn the base vocabulary from `text` and return the tokenizer.

    The text is cut into pieces first, then BPE learns merges inside the
    base strings only. A word with a capital first letter is counted in
    lower case. A determiner or preposition that got attached isn't
    counted, but one that stayed a plain token is.
    """
    cutter = CoBPETokenizer([], groups)
    base_counts = Counter(piece.base for piece in cutter.pieces(text))
    return CoBPETokenizer(train_bpe_on_chunks(base_counts, vocab_size), groups)


def load_cobpe(data: dict) -> CoBPETokenizer:
    """Rebuild a tokenizer from CoBPETokenizer.to_dict()."""
    groups = [ModifierGroup(group["name"], tuple(group["values"])) for group in data["groups"]]
    return CoBPETokenizer(data["merges"], groups)

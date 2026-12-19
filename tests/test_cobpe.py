import pytest

from pocketgpt.cobpe import (
    BASE_CAP,
    DET,
    DET_CAP,
    PREFIX,
    PREP,
    PREP_CAP,
    SPACE,
    SUFFIX,
    CoBPETokenizer,
    ModifierGroup,
    capitalize_first_bytes,
    default_groups,
    train_cobpe,
)
from pocketgpt.tokenizer import load_tokenizer

TRICKY = "Hi, it's 2026!\tsnake_case  x\n\n*MOT:\twhat's that?  Café Über 漢字 🙂\n"
TEXT = "On the table. The cat sat on the mat. In the box, a dog's toy! I don't know.\n" * 30


@pytest.fixture(scope="module")
def tokenizer():
    return train_cobpe(TEXT, vocab_size=600)


def value(group: int, text: str) -> int:
    """The index of `text` in modifier group `group`."""
    return default_groups()[group].values.index(text)


def modifiers(row):
    return row[1:]


def base_text(tokenizer, row) -> bytes:
    return tokenizer.base.token_bytes[row[0]]


def test_the_papers_example_is_one_position(tokenizer):
    rows = tokenizer.encode("On the table.")
    assert len(rows) == 1
    (row,) = rows
    assert base_text(tokenizer, row) == b"table"
    mods = modifiers(row)
    assert mods[PREP] == value(PREP, "on") and mods[PREP_CAP] == 1
    assert mods[DET] == value(DET, "the") and mods[DET_CAP] == 0
    assert mods[SUFFIX] == value(SUFFIX, ".")
    assert mods[SPACE] == 0 and mods[BASE_CAP] == 0


def test_a_capitalized_determiner_attaches_with_its_capital(tokenizer):
    (row,) = tokenizer.encode("The cat")
    assert base_text(tokenizer, row) == b"cat"
    assert modifiers(row)[DET] == value(DET, "the") and modifiers(row)[DET_CAP] == 1


def test_a_capitalized_word_is_stored_in_lower_case_with_a_flag(tokenizer):
    (row,) = tokenizer.encode(" Cat")
    assert base_text(tokenizer, row) == b"cat"
    assert modifiers(row)[BASE_CAP] == 1 and modifiers(row)[SPACE] == 1


@pytest.mark.parametrize("word", ["CAT", "McCat", "cAT"])
def test_words_with_other_capitals_are_kept_as_written(tokenizer, word):
    rows = tokenizer.encode(word)
    assert all(modifiers(row)[BASE_CAP] == 0 for row in rows)
    assert tokenizer.decode(rows) == word


def test_an_all_caps_preposition_is_not_attached(tokenizer):
    rows = tokenizer.encode("ON the mat")
    assert all(modifiers(row)[PREP] == 0 for row in rows)
    assert tokenizer.decode(rows) == "ON the mat"


def test_a_determiner_with_nothing_after_it_stays_a_plain_token(tokenizer):
    rows = tokenizer.encode("I saw the.")
    assert all(modifiers(row)[DET] == 0 for row in rows)
    assert tokenizer.decode(rows) == "I saw the."


def test_a_space_is_not_carried_across_a_newline(tokenizer):
    rows = tokenizer.encode("\n the")
    assert base_text(tokenizer, rows[0]) == b"\n"
    assert modifiers(rows[0])[SPACE] == 0


def test_two_spaces_are_not_collapsed_into_one(tokenizer):
    rows = tokenizer.encode("a  cat")
    assert tokenizer.decode(rows) == "a  cat"
    assert sum(row[0] == ord(" ") for row in rows) == 1  # one space is a plain token, one is a flag


def test_prefix_punctuation_does_not_attach_across_a_space(tokenizer):
    rows = tokenizer.encode('" cat')
    assert all(modifiers(row)[PREFIX] == 0 for row in rows)
    assert tokenizer.decode(rows) == '" cat'


def test_prefix_punctuation_attaches_to_the_next_word(tokenizer):
    (row,) = tokenizer.encode('("cat')
    assert modifiers(row)[PREFIX] == value(PREFIX, '("')


def test_a_suffix_is_not_taken_when_a_letter_follows(tokenizer):
    rows = tokenizer.encode("rock'n'roll")
    assert tokenizer.decode(rows) == "rock'n'roll"
    assert all(modifiers(row)[SUFFIX] == 0 for row in rows)


def test_the_longest_suffix_wins(tokenizer):
    rows = tokenizer.encode('cat."')
    assert modifiers(rows[-1])[SUFFIX] == value(SUFFIX, '."')


def test_front_modifiers_go_on_the_first_piece_and_the_suffix_on_the_last():
    tokenizer = CoBPETokenizer([])  # no merges, so every word is one token per byte
    rows = tokenizer.encode(" In the cat.")
    assert [row[0] for row in rows] == [ord("c"), ord("a"), ord("t")]
    first, middle, last = (modifiers(row) for row in rows)
    assert first[SPACE] == 1 and first[PREP] == value(PREP, "in") and first[PREP_CAP] == 1
    assert first[DET] == value(DET, "the") and first[SUFFIX] == 0
    assert middle == [0] * 8
    assert last[SUFFIX] == value(SUFFIX, ".") and last[PREP] == 0


def test_the_capital_stays_in_the_word_when_the_first_token_is_half_a_letter():
    # No merges, so "É" is two byte tokens and the capital can't be a flag.
    tokenizer = CoBPETokenizer([])
    rows = tokenizer.encode("École")
    assert all(modifiers(row)[BASE_CAP] == 0 for row in rows)
    assert tokenizer.decode(rows) == "École"


@pytest.mark.parametrize("text", [TRICKY, TEXT, "", " ", "\n\n", "ß Straße İstanbul ǅemal", "a.5 _x_ 'cause (it) [is]"])
def test_round_trip_for_any_text(tokenizer, text):
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_position_byte_lengths_add_up_to_the_text(tokenizer):
    rows = tokenizer.encode(TRICKY)
    assert sum(tokenizer.position_byte_lengths(rows)) == len(TRICKY.encode("utf-8"))


def test_encode_flat_holds_the_same_rows(tokenizer):
    rows = tokenizer.encode(TRICKY)
    flat = tokenizer.encode_flat(TRICKY)
    assert list(flat) == [n for row in rows for n in row]


def test_compounds_take_fewer_positions_than_bpe(tokenizer):
    from pocketgpt.bpe import BPETokenizer, train_bpe

    bpe = BPETokenizer(train_bpe(TEXT, vocab_size=600))
    assert len(tokenizer.encode(TEXT)) < len(bpe.encode(TEXT))


def test_the_base_vocabulary_is_learned_on_bases_only():
    tokenizer = train_cobpe("The dog ran. The dog sat. " * 50, vocab_size=400)
    tokens = set(tokenizer.base.token_bytes[256:])
    assert b"dog" in tokens
    # "The" is always attached as a determiner, so it's never counted.
    assert not any(b"The" in token or b"the" in token for token in tokens)
    # Bases have no space in front: the space is a modifier.
    assert not any(token.startswith(b" ") for token in tokens)


def test_save_and_load_give_the_same_tokenizer(tokenizer, tmp_path):
    path = tmp_path / "cobpe.json"
    tokenizer.save(path)
    loaded = load_tokenizer(str(path))
    assert loaded.merges == tokenizer.merges
    assert loaded.groups == tokenizer.groups
    assert loaded.encode(TRICKY) == tokenizer.encode(TRICKY)


def test_group_sizes_count_the_nothing_here_value(tokenizer):
    sizes = tokenizer.group_sizes
    assert len(sizes) == 8
    assert sizes[SPACE] == 2 and sizes[PREP] == 10 and sizes[DET] == 11


def test_groups_must_come_in_the_rendering_order():
    groups = default_groups()
    groups[0], groups[1] = groups[1], groups[0]
    with pytest.raises(ValueError):
        CoBPETokenizer([], groups)


def test_capitalize_first_bytes_handles_whole_and_partial_letters():
    assert capitalize_first_bytes(b"cat") == b"Cat"
    assert capitalize_first_bytes("école".encode()) == "École".encode()
    assert capitalize_first_bytes(b"\xc3") == b"\xc3"  # half of a letter: left alone


def test_a_custom_value_list_is_used_by_the_pattern():
    groups = default_groups()
    groups[DET] = ModifierGroup("determiner", ("", "the", "this"))
    tokenizer = CoBPETokenizer([], groups)
    (row,) = tokenizer.encode("this x")
    assert modifiers(row)[DET] == 2

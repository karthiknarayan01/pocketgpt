import pytest

from pocketgpt.bpe import BPETokenizer, load_bpe, merge_pair, split_into_chunks, train_bpe

TRICKY = "Hi, it's 2026!\tsnake_case  x\n\n*MOT:\twhat's that?  Café 漢字 🙂\n"


def test_chunks_always_join_back_into_the_original_text():
    assert "".join(split_into_chunks(TRICKY)) == TRICKY


def test_words_keep_the_space_in_front_of_them():
    assert split_into_chunks("the cat sat") == ["the", " cat", " sat"]


def test_contractions_are_their_own_chunks():
    assert split_into_chunks("it's") == ["it", "'s"]


def test_the_most_common_pair_is_merged_first():
    # Chunks: "ab", " ab", " ab", " cd". The pair (a, b) appears 3 times,
    # (space, a) twice, and everything else once.
    merges = train_bpe("ab ab ab cd", vocab_size=257)
    assert merges == [(ord("a"), ord("b"))]


def test_later_merges_can_build_on_earlier_ones():
    merges = train_bpe("ab ab ab ab", vocab_size=258)
    # First a+b becomes 256. Then space+256 is the most common pair.
    assert merges == [(ord("a"), ord("b")), (ord(" "), 256)]


def test_no_token_crosses_a_chunk_boundary():
    text = "the cat sat on the mat. the cat sat on the hat.\n" * 50
    tokenizer = BPETokenizer(train_bpe(text, vocab_size=400))
    for token in tokenizer.token_bytes[256:]:
        assert b" " not in token[1:], token  # a space can only lead a token
        assert b"\n" not in token or token.strip(b"\n") == b"", token


def test_merge_pair_replaces_left_to_right_without_overlaps():
    assert merge_pair([1, 1, 1], (1, 1), 9) == [9, 1]
    assert merge_pair([1, 2, 3, 1, 2], (1, 2), 9) == [9, 3, 9]


def test_encoding_applies_merges_in_the_order_they_were_learned():
    # Merge 0 is a+b, merge 1 is b+c. In "abc", a+b was learned first, so
    # it wins even though b+c also matches.
    a, b, c = ord("a"), ord("b"), ord("c")
    tokenizer = BPETokenizer([(a, b), (b, c)])
    assert tokenizer.encode("abc") == [256, c]


def test_round_trip_for_any_text_even_with_bytes_the_merges_never_saw():
    tokenizer = BPETokenizer(train_bpe("plain english words only " * 20, vocab_size=300))
    assert tokenizer.decode(tokenizer.encode(TRICKY)) == TRICKY


def test_common_words_become_single_tokens():
    tokenizer = BPETokenizer(train_bpe("the cat and the dog and the bird " * 100, vocab_size=320))
    assert len(tokenizer.encode(" the")) == 1


def test_byte_lengths_add_up_to_the_text_length():
    tokenizer = BPETokenizer(train_bpe("the cat sat on the mat " * 30, vocab_size=300))
    ids = tokenizer.encode(TRICKY)
    lengths = tokenizer.token_byte_lengths()
    assert sum(lengths[i] for i in ids) == len(TRICKY.encode("utf-8"))


def test_save_and_load_give_the_same_tokenizer(tmp_path):
    tokenizer = BPETokenizer(train_bpe("the cat sat on the mat " * 30, vocab_size=300))
    tokenizer.save(tmp_path / "bpe.json")
    loaded = load_bpe(tmp_path / "bpe.json")
    assert loaded.vocab_size == tokenizer.vocab_size
    assert loaded.encode(TRICKY) == tokenizer.encode(TRICKY)


def test_vocab_size_must_be_above_256():
    with pytest.raises(ValueError):
        train_bpe("abc", vocab_size=256)


def test_loading_a_file_that_is_not_bpe_is_an_error(tmp_path):
    (tmp_path / "other.json").write_text('{"type": "something else"}')
    with pytest.raises(ValueError):
        load_bpe(tmp_path / "other.json")


def test_training_on_counted_chunks_matches_training_on_the_text():
    from collections import Counter

    from pocketgpt.bpe import train_bpe_on_chunks

    text = "the cat sat on the mat. the cat sat on the hat.\n" * 20
    assert train_bpe_on_chunks(Counter(split_into_chunks(text)), 300) == train_bpe(text, 300)

from pocketgpt.tokenizer import ByteTokenizer


def test_ascii_is_one_byte_per_character():
    assert ByteTokenizer().encode("hi!") == [104, 105, 33]


def test_non_ascii_characters_take_several_bytes():
    tok = ByteTokenizer()
    assert tok.encode("é") == [195, 169]
    assert tok.encode("漢") == [230, 188, 162]


def test_round_trip_for_mixed_text():
    tok = ByteTokenizer()
    text = "H-1B petition, § 214(i) — naïve 漢字\n"
    assert tok.decode(tok.encode(text)) == text


def test_every_id_is_inside_the_vocabulary():
    tok = ByteTokenizer()
    ids = tok.encode("any text at all: ü ß 🙂")
    assert all(0 <= i < tok.vocab_size for i in ids)


def test_decode_tolerates_a_broken_multibyte_character():
    # The first byte of "é" with nothing after it. A half-trained model can write this.
    assert ByteTokenizer().decode([104, 195]) == "h�"

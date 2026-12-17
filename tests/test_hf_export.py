import pytest
import torch

pytest.importorskip("transformers")

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from pocketgpt.bpe import BPETokenizer, train_bpe  # noqa: E402
from pocketgpt.cobpe_model import CoBPELanguageModel  # noqa: E402
from pocketgpt.hf_export import bytes_to_unicode, to_gpt2, to_hf_tokenizer  # noqa: E402
from pocketgpt.tokenizer import ByteTokenizer  # noqa: E402
from pocketgpt.transformer import TransformerLanguageModel  # noqa: E402

TRICKY = "Hi, it's 2026!\tsnake_case  x\n\n*MOT:\twhat's that?  Café 漢字 🙂\n"


def make_model(vocab_size=256, tie_embeddings=False, **kwargs):
    torch.manual_seed(0)
    model = TransformerLanguageModel(vocab_size, 32, 4, 64, num_layers=2, tie_embeddings=tie_embeddings, **kwargs)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.05)  # move the norms and biases off their starting values
    return model.eval()


@pytest.mark.parametrize("tie_embeddings, vocab_size", [(False, 256), (True, 300)])
def test_gpt2_gives_the_same_scores(tie_embeddings, vocab_size):
    model = make_model(vocab_size, tie_embeddings)
    ids = torch.randint(0, vocab_size, (2, 40))
    gpt2 = to_gpt2(model)
    assert torch.allclose(gpt2(ids).logits, model(ids)[0], atol=1e-5)
    assert gpt2.config.tie_word_embeddings == tie_embeddings


@pytest.mark.parametrize(
    "model",
    [
        make_model(position="sinusoidal"),
        make_model(norm="post"),
        make_model(feed_forward="relu"),
        CoBPELanguageModel(300, [2, 3], 16, 4, 32),
    ],
)
def test_shapes_gpt2_cannot_express_are_refused(model):
    with pytest.raises(ValueError):
        to_gpt2(model)


def test_the_byte_map_is_gpt2s():
    mapping = bytes_to_unicode()
    assert len(set(mapping.values())) == 256
    assert mapping[ord(" ")] == "Ġ" and mapping[ord("\n")] == "Ċ" and mapping[ord("a")] == "a"


def test_the_bpe_tokenizer_gives_the_same_ids_after_a_newline():
    tokenizer = BPETokenizer(train_bpe("the cat sat on the mat. it's 12 cats!\n" * 50, vocab_size=320))
    hf = to_hf_tokenizer(tokenizer)
    for text in (TRICKY, "the cat sat on the mat", "The cats annoy Tim."):
        assert hf(text)["input_ids"] == [10] + tokenizer.encode(text)


def test_the_byte_tokenizer_gives_the_same_ids_after_a_newline():
    hf = to_hf_tokenizer(ByteTokenizer())
    assert hf(TRICKY)["input_ids"] == [10] + list(TRICKY.encode("utf-8"))


def test_offsets_point_at_the_characters_each_token_covers():
    # The pipeline uses these to find which tokens belong to the completion.
    tokenizer = BPETokenizer(train_bpe("the cats annoy tim " * 50, vocab_size=300))
    offsets = to_hf_tokenizer(tokenizer)("the cats", return_offsets_mapping=True)["offset_mapping"]
    assert offsets[0] == (0, 0)  # the added newline covers no characters
    assert offsets[-1][1] == len("the cats")


def test_inputs_that_fit_the_window_score_as_plain_gpt2():
    model = make_model()
    gpt2 = to_gpt2(model)
    ids = torch.randint(0, 256, (2, 64))
    assert torch.allclose(gpt2(ids, attention_mask=torch.ones_like(ids)).logits, model(ids)[0], atol=1e-5)


def test_a_row_longer_than_the_window_is_scored_on_its_last_window():
    model = make_model()  # window 64
    gpt2 = to_gpt2(model)
    ids = torch.randint(0, 256, (2, 100))
    mask = torch.ones_like(ids)
    mask[1, 70:] = 0  # row 1 has 70 real tokens, then right padding
    logits = gpt2(ids, attention_mask=mask).logits
    assert logits.shape == (2, 100, 256)
    assert torch.allclose(logits[0, 36:], model(ids[:1, 36:])[0][0], atol=1e-5)
    assert torch.allclose(logits[1, 6:70], model(ids[1:, 6:70])[0][0], atol=1e-5)
    assert (logits[0, :36] == 0).all() and (logits[1, 70:] == 0).all()


def test_a_saved_folder_loads_with_the_auto_classes(tmp_path):
    model = make_model(300, tie_embeddings=True)
    tokenizer = BPETokenizer(train_bpe("the cat sat on the mat\n" * 50, vocab_size=300))
    to_gpt2(model).save_pretrained(tmp_path)
    to_hf_tokenizer(tokenizer).save_pretrained(tmp_path)
    assert (tmp_path / "hf_window_model.py").exists()
    loaded = AutoModelForCausalLM.from_pretrained(tmp_path, trust_remote_code=True).eval()
    assert type(loaded).__name__ == "WindowedGPT2LMHeadModel"
    ids = AutoTokenizer.from_pretrained(tmp_path)("the cat sat", return_tensors="pt")["input_ids"]
    assert ids[0].tolist() == [10] + tokenizer.encode("the cat sat")
    with torch.no_grad():
        assert torch.allclose(loaded(ids).logits, model(ids)[0], atol=1e-5)

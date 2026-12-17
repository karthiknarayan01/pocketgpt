import math

import pytest
import torch

from scripts.train import evaluate_every_position
from pocketgpt.data import position_byte_lengths
from pocketgpt.blimp import MinimalPair, score_pairs
from pocketgpt.bpe import BPETokenizer, train_bpe
from pocketgpt.tokenizer import ByteTokenizer, load_tokenizer
from pocketgpt.transformer import TransformerLanguageModel

CPU = torch.device("cpu")


def make_model(vocab_size, tie_embeddings):
    torch.manual_seed(0)
    return TransformerLanguageModel(
        vocab_size=vocab_size, embedding_dim=16, num_heads=2, context_length=32, tie_embeddings=tie_embeddings
    )


def test_load_tokenizer_gives_bytes_or_a_saved_bpe(tmp_path):
    assert isinstance(load_tokenizer("byte"), ByteTokenizer)
    trained = BPETokenizer(train_bpe("the cat sat " * 20, vocab_size=280))
    trained.save(tmp_path / "bpe.json")
    assert load_tokenizer(str(tmp_path / "bpe.json")).encode("the cat") == trained.encode("the cat")


def test_tied_embeddings_are_one_shared_matrix():
    model = make_model(vocab_size=300, tie_embeddings=True)
    assert model.unembedding.weight is model.token_embedding.weight


def test_tying_saves_one_vocab_by_c_matrix():
    separate = sum(p.numel() for p in make_model(300, tie_embeddings=False).parameters())
    tied = sum(p.numel() for p in make_model(300, tie_embeddings=True).parameters())
    assert separate - tied == 300 * 16


def test_tied_model_still_starts_at_a_uniform_guess():
    model = make_model(vocab_size=300, tie_embeddings=True)
    _, loss = model(torch.randint(0, 300, (8, 32)), torch.randint(0, 300, (8, 32)))
    assert abs(loss.item() - math.log(300)) < 0.05


def test_both_uses_of_a_tied_matrix_send_it_gradient():
    model = make_model(vocab_size=300, tie_embeddings=True)
    ids = torch.tensor([[5, 6, 7]])
    _, loss = model(ids, torch.tensor([[200, 201, 202]]))
    loss.backward()
    grad = model.token_embedding.weight.grad
    assert grad[5].abs().sum() > 0  # used as an input embedding
    assert grad[200].abs().sum() > 0  # used only as an output row


def test_bits_per_byte_for_the_byte_tokenizer_is_just_the_loss_in_bits():
    model = make_model(vocab_size=256, tie_embeddings=False).eval()
    ids = torch.randint(0, 256, (100,))
    result = evaluate_every_position(model, ids, CPU, context_length=32, position_bytes=torch.ones(100))
    assert result["bits_per_byte"] == pytest.approx(result["loss"] / math.log(2))


def test_bits_per_byte_divides_by_the_bytes_the_targets_cover():
    # If every token stood for 4 bytes, the same loss is spread over 4x the
    # text, so bits per byte is a quarter of bits per token.
    model = make_model(vocab_size=300, tie_embeddings=False).eval()
    ids = torch.randint(0, 300, (100,))
    result = evaluate_every_position(model, ids, CPU, context_length=32, position_bytes=torch.full((100,), 4))
    assert result["bits_per_byte"] == pytest.approx(result["loss"] / math.log(2) / 4)


def test_bits_per_byte_leaves_out_the_first_position_which_is_never_a_target():
    model = make_model(vocab_size=300, tie_embeddings=False).eval()
    ids = torch.randint(0, 300, (100,))
    position_bytes = torch.full((100,), 4)
    position_bytes[0] = 1000
    result = evaluate_every_position(model, ids, CPU, context_length=32, position_bytes=position_bytes)
    assert result["bits_per_byte"] == pytest.approx(result["loss"] / math.log(2) / 4)


def test_position_byte_lengths_for_bpe_follow_the_tokens():
    tokenizer = BPETokenizer(train_bpe("the cat sat " * 20, vocab_size=280))
    ids = torch.tensor(tokenizer.encode("the cat sat on it"))
    assert position_byte_lengths(tokenizer, ids).sum().item() == len("the cat sat on it")


def test_blimp_scoring_works_with_a_bpe_tokenizer():
    tokenizer = BPETokenizer(train_bpe("The cats annoy Tim. The cat annoys Tim. " * 30, vocab_size=300))
    model = make_model(vocab_size=tokenizer.vocab_size, tie_embeddings=True).eval()
    result = score_pairs(model, [MinimalPair("agreement", "The cats annoy Tim.", "The cats annoys Tim.")], tokenizer, CPU, 32)
    assert result["pairs"] == 1


def test_blimp_refuses_a_tokenizer_that_merges_the_prefix_into_the_sentence():
    class MergesNewlineWithNextLetter(ByteTokenizer):
        vocab_size = 300

        def encode(self, text):
            ids = super().encode(text)
            return [299] + ids[2:] if ids[:1] == [10] and len(ids) > 1 else ids

    model = make_model(vocab_size=300, tie_embeddings=False).eval()
    with pytest.raises(ValueError):
        score_pairs(model, [MinimalPair("p", "Hi.", "Ho.")], MergesNewlineWithNextLetter(), CPU, 32)

import pytest
import torch

from pocketgpt.bigram import BigramLanguageModel
from pocketgpt.generate import generate


def test_appends_the_requested_number_of_tokens():
    model = BigramLanguageModel(vocab_size=20, embedding_dim=8)
    out = generate(model, torch.tensor([[1, 2], [3, 4]]), max_new_tokens=5)
    assert out.shape == (2, 7)
    assert out[:, :2].tolist() == [[1, 2], [3, 4]]


def test_same_seed_gives_same_text():
    model = BigramLanguageModel(vocab_size=20, embedding_dim=8)
    prompt = torch.tensor([[0]])
    a = generate(model, prompt, 10, generator=torch.Generator().manual_seed(3))
    b = generate(model, prompt, 10, generator=torch.Generator().manual_seed(3))
    assert torch.equal(a, b)


def test_low_temperature_follows_the_most_likely_token():
    # Set the weights by hand so the top pick after token i is (i + 1) % 4.
    model = BigramLanguageModel(vocab_size=4, embedding_dim=4)
    with torch.no_grad():
        model.token_embedding.weight.copy_(torch.eye(4))
        model.unembedding.weight.copy_(torch.roll(torch.eye(4), shifts=1, dims=0) * 3.0)
    out = generate(model, torch.tensor([[0]]), max_new_tokens=8, temperature=0.01)
    assert out[0].tolist() == [0, 1, 2, 3, 0, 1, 2, 3, 0]


def test_rejects_non_positive_temperature():
    model = BigramLanguageModel(vocab_size=4, embedding_dim=4)
    with pytest.raises(ValueError):
        generate(model, torch.tensor([[0]]), 1, temperature=0.0)


def test_prompt_longer_than_the_context_is_cut_to_the_last_tokens():
    from pocketgpt.transformer import TransformerLanguageModel

    model = TransformerLanguageModel(vocab_size=20, embedding_dim=8, num_heads=1, context_length=4)
    prompt = torch.randint(0, 20, (1, 10))
    out = generate(model, prompt, max_new_tokens=6, context_length=4)
    assert out.shape == (1, 16)
    assert torch.equal(out[:, :10], prompt)

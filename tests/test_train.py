import torch

from scripts.train import evaluate_every_position
from pocketgpt.transformer import TransformerLanguageModel
from pocketgpt.bigram import BigramLanguageModel


def test_bigram_scoring_matches_scoring_everything_at_once():
    # Windows of 7 don't divide 49 predictions evenly, so this also covers a
    # short last window.
    torch.manual_seed(0)
    model = BigramLanguageModel(vocab_size=20, embedding_dim=8)
    ids = torch.randint(0, 20, (50,))

    windowed = evaluate_every_position(model, ids, torch.device("cpu"), context_length=7, windows_per_batch=3)

    logits, loss = model(ids[None, :-1], ids[None, 1:])
    accuracy = (logits.argmax(dim=-1) == ids[None, 1:]).float().mean().item()
    assert abs(windowed["loss"] - loss.item()) < 1e-5
    assert abs(windowed["accuracy"] - accuracy) < 1e-6


def test_attention_scoring_uses_back_to_back_windows():
    # 21 tokens give 20 predictions: two full windows of 8, then a window of 4.
    torch.manual_seed(0)
    model = TransformerLanguageModel(vocab_size=20, embedding_dim=8, num_heads=1, context_length=8)
    ids = torch.randint(0, 20, (21,))

    windowed = evaluate_every_position(model, ids, torch.device("cpu"), context_length=8, windows_per_batch=1)

    total = 0.0
    for start, end in ((0, 8), (8, 16), (16, 20)):
        _, loss = model(ids[None, start:end], ids[None, start + 1 : end + 1])
        total += loss.item() * (end - start)
    assert abs(windowed["loss"] - total / 20) < 1e-5

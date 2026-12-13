import torch

from scripts.train_bigram import evaluate_every_position
from tinylm.bigram import BigramLanguageModel


def test_chunked_scoring_matches_scoring_everything_at_once():
    # Chunks of 7 don't divide 50 evenly, so this also covers a short last chunk.
    torch.manual_seed(0)
    model = BigramLanguageModel(vocab_size=20, embedding_dim=8)
    ids = torch.randint(0, 20, (50,))

    chunked = evaluate_every_position(model, ids, torch.device("cpu"), chunk_size=7)

    logits, loss = model(ids[None, :-1], ids[None, 1:])
    accuracy = (logits.argmax(dim=-1) == ids[None, 1:]).float().mean().item()
    assert abs(chunked["loss"] - loss.item()) < 1e-5
    assert abs(chunked["accuracy"] - accuracy) < 1e-6

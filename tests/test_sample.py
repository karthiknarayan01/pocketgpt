import argparse

import torch

from scripts.sample import load_model
from scripts.train import build_model
from pocketgpt.checkpoint import save_checkpoint
from pocketgpt.generate import generate


def training_settings():
    # The same fields scripts/train.py saves as the checkpoint's config.
    return argparse.Namespace(
        model="transformer",
        embedding_dim=16,
        num_heads=2,
        context_length=8,
        num_layers=2,
        position="learned",
        feed_forward="gelu",
        residual=True,
        norm="pre",
        dropout=0.1,
        tie_embeddings=False,
    )


def test_a_loaded_model_writes_exactly_what_the_trained_one_did(tmp_path):
    settings = training_settings()
    torch.manual_seed(0)
    trained = build_model(settings, vocab_size=256)
    optimizer = torch.optim.AdamW(trained.parameters())
    save_checkpoint(tmp_path / "best.pt", trained, optimizer, step=10, config=vars(settings), best_val=1.0)

    loaded, context_length, _ = load_model(tmp_path / "best.pt", torch.device("cpu"))
    trained.eval()
    prompt = torch.tensor([[10, 20, 30]])
    a = generate(trained, prompt, 20, generator=torch.Generator().manual_seed(5), context_length=8)
    b = generate(loaded, prompt, 20, generator=torch.Generator().manual_seed(5), context_length=context_length)
    assert context_length == 8
    assert torch.equal(a, b)


def test_a_loaded_model_is_in_eval_mode_so_dropout_is_off(tmp_path):
    settings = training_settings()
    model = build_model(settings, vocab_size=256)
    save_checkpoint(tmp_path / "best.pt", model, torch.optim.AdamW(model.parameters()), 0, vars(settings), 1.0)
    loaded, _, _ = load_model(tmp_path / "best.pt", torch.device("cpu"))
    assert not loaded.training

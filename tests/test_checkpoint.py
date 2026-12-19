import torch

from pocketgpt.checkpoint import load_checkpoint, save_checkpoint
from pocketgpt.transformer import TransformerLanguageModel


def make_model(seed=0):
    torch.manual_seed(seed)
    return TransformerLanguageModel(vocab_size=50, embedding_dim=16, num_heads=2, context_length=8)


def take_steps(model, optimizer, steps, seed):
    generator = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        ids = torch.randint(0, 50, (4, 9), generator=generator)
        _, loss = model(ids[:, :-1], ids[:, 1:])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def test_a_saved_model_loads_back_with_the_same_weights_and_details(tmp_path):
    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    take_steps(model, optimizer, 3, seed=0)
    save_checkpoint(tmp_path / "ckpt.pt", model, optimizer, step=3, config={"lr": 1e-3}, best_val=2.5)

    loaded = load_checkpoint(tmp_path / "ckpt.pt", torch.device("cpu"))
    fresh = make_model(seed=1)
    fresh.load_state_dict(loaded["model"])
    for a, b in zip(model.parameters(), fresh.parameters()):
        assert torch.equal(a, b)
    assert (loaded["step"], loaded["config"], loaded["best_val"]) == (3, {"lr": 1e-3}, 2.5)


def test_resuming_continues_exactly_like_an_unbroken_run(tmp_path):
    # Run A: 6 steps in one go.
    # Run B: 3 steps, save, load into a fresh model and optimizer, 3 more.
    # With the same batches, B must end up with exactly A's weights. That
    # only works if the optimizer's running averages were saved too.
    run_a = make_model()
    opt_a = torch.optim.AdamW(run_a.parameters(), lr=1e-2)
    take_steps(run_a, opt_a, 3, seed=0)
    take_steps(run_a, opt_a, 3, seed=1)

    run_b = make_model()
    opt_b = torch.optim.AdamW(run_b.parameters(), lr=1e-2)
    take_steps(run_b, opt_b, 3, seed=0)
    save_checkpoint(tmp_path / "ckpt.pt", run_b, opt_b, step=3, config={}, best_val=0.0)

    loaded = load_checkpoint(tmp_path / "ckpt.pt", torch.device("cpu"))
    resumed = make_model(seed=1)
    resumed.load_state_dict(loaded["model"])
    opt_resumed = torch.optim.AdamW(resumed.parameters(), lr=1e-2)
    opt_resumed.load_state_dict(loaded["optimizer"])
    take_steps(resumed, opt_resumed, 3, seed=1)

    for a, b in zip(run_a.parameters(), resumed.parameters()):
        assert torch.allclose(a, b, atol=1e-6)


def test_saving_leaves_no_temporary_file_behind(tmp_path):
    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters())
    save_checkpoint(tmp_path / "runs" / "latest.pt", model, optimizer, step=0, config={}, best_val=1.0)
    assert sorted(p.name for p in (tmp_path / "runs").iterdir()) == ["latest.pt"]

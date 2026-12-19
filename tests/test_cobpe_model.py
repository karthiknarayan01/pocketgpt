import argparse
import math

import pytest
import torch

from scripts.sample import load_model, saved_tokenizer
from scripts.train import build_model, evaluate_every_position, uniform_guess_loss
from pocketgpt.blimp import MinimalPair, score_pairs, sentence_log_probs
from pocketgpt.checkpoint import save_checkpoint
from pocketgpt.cobpe import train_cobpe
from pocketgpt.cobpe_model import CoBPELanguageModel, generate_rows, pick
from pocketgpt.data import load_token_ids, position_byte_lengths, sample_batch
from pocketgpt.generate import write_text
from pocketgpt.modifiers import ModifierEmbedding, ModifierHead, group_offsets

CPU = torch.device("cpu")
TEXT = "On the table. The cat sat on the mat. In the box, a dog's toy! I don't know.\n" * 30


@pytest.fixture(scope="module")
def tokenizer():
    return train_cobpe(TEXT, vocab_size=400)


def make_model(tokenizer, **kwargs):
    torch.manual_seed(0)
    settings = dict(embedding_dim=16, num_heads=2, context_length=32, num_layers=2, tie_embeddings=True)
    settings.update(kwargs)
    return CoBPELanguageModel(tokenizer.vocab_size, tokenizer.group_sizes, **settings)


def rows_tensor(tokenizer, text):
    return torch.tensor(tokenizer.encode(text))


def test_group_offsets_are_where_each_group_starts():
    assert group_offsets([2, 3, 4]).tolist() == [0, 2, 5]


def test_a_position_adds_one_embedding_per_group():
    embedding = ModifierEmbedding([2, 3], embedding_dim=4, init_std=1.0)
    table = embedding.table.weight
    out = embedding(torch.tensor([[[1, 2]]]))  # group 0 value 1, group 1 value 2
    assert torch.allclose(out[0, 0], table[1] + table[2 + 2])


def test_the_head_starts_with_every_gate_at_a_half_and_the_correction_off():
    head = ModifierHead([2, 3], embedding_dim=8)
    hidden, base = torch.randn(5, 8), torch.randn(5, 8)
    assert torch.allclose(torch.sigmoid(head.gate(hidden)), torch.full((5, 2), 0.5))
    assert head.refine.weight.abs().sum() == 0
    scores = head(hidden, base)
    assert [s.shape for s in scores] == [(5, 2), (5, 3)]
    assert all(s.abs().max() < 0.1 for s in scores)  # close to a uniform guess


def test_the_gate_scales_only_its_own_groups_scores():
    head = ModifierHead([2, 3], embedding_dim=4)
    hidden, base = torch.randn(1, 4), torch.randn(1, 4)
    with torch.no_grad():
        head.from_hidden.weight.zero_()
        head.from_base.weight.normal_()
        head.gate.weight.zero_()
        head.gate.weight[0, :] = -1e4 * hidden[0].sign()  # gate 0 shut, gate 1 at a half
    first, second = head(hidden, base)
    assert first.abs().max() < 1e-6
    assert second.abs().max() > 0


def test_a_new_model_starts_near_a_uniform_guess(tokenizer):
    model = make_model(tokenizer)
    rows = rows_tensor(tokenizer, TEXT)
    x, y = rows[None, :32], rows[None, 1:33]
    _, loss = model(x, y)
    assert loss.item() == pytest.approx(uniform_guess_loss(model), abs=0.1)


def test_the_loss_adds_the_base_and_every_group(tokenizer):
    model = make_model(tokenizer).eval()
    rows = rows_tensor(tokenizer, TEXT)
    x, y = rows[None, :20], rows[None, 1:21]
    _, loss = model(x, y)
    hidden = model.hidden_states(x)
    by_hand = pick(model.backbone.unembedding(hidden), y[..., 0])
    for group, scores in enumerate(model.modifier_logits(hidden, y[..., 0])):
        by_hand = by_hand + pick(scores, y[..., 1 + group])
    assert loss.item() == pytest.approx(-by_hand.mean().item(), rel=1e-5)


def test_modifier_scores_depend_on_which_base_they_are_for(tokenizer):
    model = make_model(tokenizer).eval()
    with torch.no_grad():
        model.modifier_head.from_base.weight.normal_()
    hidden = model.hidden_states(rows_tensor(tokenizer, "the cat")[None])[:, -1]
    a = model.modifier_logits(hidden, torch.tensor([10]))
    b = model.modifier_logits(hidden, torch.tensor([11]))
    assert not torch.allclose(torch.cat(a, -1), torch.cat(b, -1))


def test_a_position_cannot_see_the_future(tokenizer):
    model = make_model(tokenizer).eval()
    rows = rows_tensor(tokenizer, TEXT)[None, :21]
    changed = rows.clone()
    changed[0, 15] = rows[0, 3]
    a = model.target_log_probs(rows[:, :-1], rows[:, 1:])
    b = model.target_log_probs(changed[:, :-1], changed[:, 1:])
    assert torch.allclose(a[:, :14], b[:, :14])
    assert not torch.allclose(a[:, 15:], b[:, 15:])


def test_every_new_part_gets_gradient(tokenizer):
    model = make_model(tokenizer)
    rows = rows_tensor(tokenizer, TEXT)
    _, loss = model(rows[None, :32], rows[None, 1:33])
    loss.backward()
    for part in (model.modifier_embedding.table, model.modifier_head.from_hidden, model.modifier_head.gate):
        assert part.weight.grad.abs().sum() > 0
    assert model.backbone.token_embedding.weight.grad.abs().sum() > 0


def test_a_few_steps_on_one_batch_lower_the_loss(tokenizer):
    model = make_model(tokenizer)
    rows = rows_tensor(tokenizer, TEXT)
    x, y = rows[None, :32], rows[None, 1:33]
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    first = None
    for _ in range(30):
        _, loss = model(x, y)
        first = first if first is not None else loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < first / 2


def test_generated_rows_are_valid_positions(tokenizer):
    model = make_model(tokenizer).eval()
    prompt = rows_tensor(tokenizer, "The cat")[None]
    out = generate_rows(model, prompt, 10, generator=torch.Generator().manual_seed(0))
    assert out.shape == (1, prompt.shape[1] + 10, 9)
    assert torch.equal(out[:, : prompt.shape[1]], prompt)
    assert (out[..., 0] < tokenizer.vocab_size).all()
    for group, size in enumerate(tokenizer.group_sizes):
        assert (out[..., 1 + group] < size).all()
    assert isinstance(tokenizer.decode(out[0].tolist()), str)


def test_write_text_uses_the_cobpe_loop(tokenizer):
    model = make_model(tokenizer).eval()
    text = write_text(model, tokenizer, "The cat", 5, CPU)
    assert text.startswith("The cat")


def test_cobpe_text_loads_as_int32_rows(tokenizer, tmp_path):
    path = tmp_path / "text.txt"
    path.write_text(TEXT, encoding="utf-8")
    ids = load_token_ids(path, tokenizer)
    assert ids.dtype == torch.int32 and ids.shape[1] == 9
    assert ids.tolist() == tokenizer.encode(TEXT)
    x, y = sample_batch(ids, batch_size=4, context_length=8)
    assert x.shape == (4, 8, 9) and x.dtype == torch.long
    assert torch.equal(x[:, 1:], y[:, :-1])


def test_position_byte_lengths_for_cobpe_add_up_to_the_text(tokenizer):
    text = 'Hi, "On the table." I said. In 2026 the cats\' toys... ok\n'
    ids = rows_tensor(tokenizer, text)
    lengths = position_byte_lengths(tokenizer, ids)
    assert lengths.tolist() == tokenizer.position_byte_lengths(ids.tolist())
    assert lengths.sum().item() == len(text.encode("utf-8"))


def test_scoring_every_position_works_on_rows(tokenizer):
    model = make_model(tokenizer).eval()
    ids = rows_tensor(tokenizer, TEXT)[:33]  # one full window of 32 predictions
    result = evaluate_every_position(model, ids, CPU, 32, position_byte_lengths(tokenizer, ids))
    by_hand = -model.target_log_probs(ids[None, :-1], ids[None, 1:]).mean().item()
    assert result["loss"] == pytest.approx(by_hand, rel=1e-5)
    target_bytes = position_byte_lengths(tokenizer, ids)[1:].sum().item()
    assert result["bits_per_byte"] == pytest.approx(result["loss"] * 32 / math.log(2) / target_bytes)


def test_scoring_every_position_handles_a_short_last_window_of_rows(tokenizer):
    model = make_model(tokenizer).eval()
    ids = rows_tensor(tokenizer, TEXT)[:100]
    result = evaluate_every_position(model, ids, CPU, 32, windows_per_batch=2)
    assert 0 <= result["accuracy"] <= 1 and result["loss"] > 0


def test_blimp_scores_whole_positions(tokenizer):
    model = make_model(tokenizer).eval()
    totals = sentence_log_probs(model, ["The cat sat.", "On the mat."], tokenizer, CPU, 32, batch_size=2)
    rows = rows_tensor(tokenizer, "\nThe cat sat.")[None]
    by_hand = model.target_log_probs(rows[:, :-1], rows[:, 1:]).sum()
    assert totals[0].item() == pytest.approx(by_hand.item(), rel=1e-5)
    result = score_pairs(model, [MinimalPair("p", "The cats annoy Tim.", "The cats annoys Tim.")], tokenizer, CPU, 32)
    assert result["pairs"] == 1


def settings_for(tokenizer):
    return argparse.Namespace(
        model="transformer",
        embedding_dim=16,
        num_heads=2,
        context_length=16,
        num_layers=1,
        position="learned",
        feed_forward="gelu",
        residual=True,
        norm="pre",
        dropout=0.0,
        tie_embeddings=True,
        tokenizer_state=tokenizer.to_dict(),
    )


def test_build_model_gives_the_cobpe_model_when_there_are_groups(tokenizer):
    model = build_model(settings_for(tokenizer), tokenizer.vocab_size, tokenizer.group_sizes)
    assert isinstance(model, CoBPELanguageModel)
    with pytest.raises(ValueError):
        build_model(argparse.Namespace(model="bigram", embedding_dim=8), 300, tokenizer.group_sizes)


def test_a_saved_cobpe_model_loads_with_its_tokenizer(tokenizer, tmp_path):
    settings = settings_for(tokenizer)
    torch.manual_seed(0)
    trained = build_model(settings, tokenizer.vocab_size, tokenizer.group_sizes).eval()
    save_checkpoint(tmp_path / "best.pt", trained, torch.optim.AdamW(trained.parameters()), 1, vars(settings), 1.0)
    loaded, context_length, loaded_tokenizer = load_model(tmp_path / "best.pt", CPU)
    assert context_length == 16
    assert loaded_tokenizer.encode(TEXT) == tokenizer.encode(TEXT)
    rows = rows_tensor(tokenizer, "The cat sat on the mat.")[None]
    assert torch.allclose(trained.target_log_probs(rows[:, :-1], rows[:, 1:]), loaded.target_log_probs(rows[:, :-1], rows[:, 1:]))


def test_older_checkpoints_still_name_their_tokenizer():
    assert saved_tokenizer({}) == {"type": "byte"}
    assert saved_tokenizer({"tokenizer_merges": [[1, 2]]}) == {"type": "bpe", "merges": [[1, 2]]}
    assert saved_tokenizer({"tokenizer_merges": None}) == {"type": "byte"}

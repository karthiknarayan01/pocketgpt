import argparse
import copy

import pytest
import torch
from torch import nn

from scripts.sample import load_model
from scripts.train import build_model
from pocketgpt.cached_generate import generate_cached
from pocketgpt.checkpoint import load_checkpoint, save_checkpoint
from pocketgpt.cobpe import train_cobpe
from pocketgpt.cobpe_model import CoBPELanguageModel
from pocketgpt.layer_norm import LayerNorm
from pocketgpt.quantize import Int8Embedding, Int8Linear, model_bytes, quantize_model, quantize_rows
from pocketgpt.transformer import TransformerLanguageModel

CPU = torch.device("cpu")


def make_model(tie_embeddings=True, vocab_size=300):
    torch.manual_seed(0)
    model = TransformerLanguageModel(
        vocab_size, embedding_dim=32, num_heads=4, context_length=16, num_layers=2, tie_embeddings=tie_embeddings
    )
    return model.eval()


def test_the_docstring_example_lands_exactly_on_levels():
    q, scale = quantize_rows(torch.tensor([[0.50, -1.27, 0.03, 0.90]]))
    assert q.tolist() == [[50, -127, 3, 90]]
    assert scale.item() == pytest.approx(0.01)


def test_every_weight_moves_by_at_most_half_a_level():
    weight = torch.randn(64, 48)
    q, scale = quantize_rows(weight)
    assert q.dtype == torch.int8
    assert ((q.float() * scale - weight).abs() <= scale / 2 + 1e-7).all()


def test_one_scale_per_row_keeps_an_outlier_from_hurting_the_other_rows():
    weight = torch.randn(8, 100) * 0.01
    weight[0, 0] = 10.0  # one huge weight in row 0
    errors = {}
    for granularity in ("tensor", "channel"):
        q, scale = quantize_rows(weight, granularity)
        errors[granularity] = (q.float() * scale - weight)[1:].abs().mean().item()
    assert errors["channel"] < errors["tensor"] / 10


def test_a_row_of_zeros_stays_zeros():
    q, scale = quantize_rows(torch.zeros(2, 5))
    assert (q == 0).all() and torch.isfinite(scale).all()


def test_an_unknown_granularity_is_refused():
    with pytest.raises(ValueError):
        quantize_rows(torch.randn(2, 2), "block")


def test_an_int8_linear_layer_is_close_to_the_float_one():
    torch.manual_seed(0)
    layer = nn.Linear(48, 32)
    q, scale = quantize_rows(layer.weight)
    int8 = Int8Linear(q, scale, layer.bias)
    x = torch.randn(5, 48)
    assert torch.allclose(int8(x), layer(x), atol=0.02)


def test_an_int8_embedding_looks_up_the_dequantized_rows():
    table = torch.randn(10, 6)
    q, scale = quantize_rows(table)
    embedding = Int8Embedding(q, scale)
    ids = torch.tensor([[3, 7, 3]])
    assert torch.allclose(embedding(ids), embedding.weight[ids])


def test_every_linear_and_embedding_is_replaced_and_layer_norms_are_left_alone():
    model = quantize_model(make_model())
    kinds = [type(m) for m in model.modules()]
    assert nn.Linear not in kinds and nn.Embedding not in kinds
    assert Int8Linear in kinds and Int8Embedding in kinds
    assert any(isinstance(m, LayerNorm) for m in model.modules())


def test_tied_embeddings_share_one_set_of_int8_numbers():
    model = quantize_model(make_model(tie_embeddings=True))
    assert model.unembedding.q is model.token_embedding.q
    assert model.unembedding.scale is model.token_embedding.scale


def test_weights_take_about_a_quarter_of_the_memory():
    model = make_model()
    before = model_bytes(model)
    after = model_bytes(quantize_model(copy.deepcopy(model)))
    # Layer norms and scales stay float32, so it's a bit more than a quarter.
    assert 0.25 < after / before < 0.35


def test_the_int8_model_gives_nearly_the_same_loss():
    model = make_model()
    ids = torch.randint(0, 300, (4, 16))
    targets = torch.randint(0, 300, (4, 16))
    _, float_loss = model(ids, targets)
    _, int8_loss = quantize_model(copy.deepcopy(model))(ids, targets)
    assert int8_loss.item() == pytest.approx(float_loss.item(), rel=0.01)


def test_a_cobpe_model_can_be_quantized_too():
    tokenizer = train_cobpe("On the table. The cat sat on the mat.\n" * 20, vocab_size=300)
    torch.manual_seed(0)
    model = CoBPELanguageModel(tokenizer.vocab_size, tokenizer.group_sizes, 16, 4, 32, tie_embeddings=True).eval()
    rows = torch.tensor(tokenizer.encode("On the table. The cat sat."))[None]
    before = model.target_log_probs(rows[:, :-1], rows[:, 1:])
    after = quantize_model(copy.deepcopy(model)).target_log_probs(rows[:, :-1], rows[:, 1:])
    assert torch.allclose(before, after, atol=0.05)


def test_an_int8_model_writes_with_the_kv_cache():
    model = quantize_model(make_model())
    out = generate_cached(model, torch.tensor([[1, 2, 3]]), 20, generator=torch.Generator().manual_seed(0))
    assert out.shape == (1, 23)


def test_an_int8_checkpoint_loads_back_into_an_int8_model(tmp_path):
    settings = argparse.Namespace(
        model="transformer",
        embedding_dim=16,
        num_heads=2,
        context_length=8,
        num_layers=2,
        position="learned",
        feed_forward="gelu",
        residual=True,
        norm="pre",
        dropout=0.0,
        tie_embeddings=True,
        quantized="channel",
    )
    torch.manual_seed(0)
    model = quantize_model(build_model(settings, vocab_size=256).eval())
    save_checkpoint(tmp_path / "int8.pt", model, None, step=0, config=vars(settings), best_val=float("nan"))
    assert load_checkpoint(tmp_path / "int8.pt", CPU)["optimizer"] is None

    loaded, _, _ = load_model(tmp_path / "int8.pt", CPU)
    assert isinstance(loaded.unembedding, Int8Linear)
    assert loaded.unembedding.q is loaded.token_embedding.q
    ids = torch.tensor([[1, 2, 3, 4]])
    assert torch.equal(loaded(ids)[0], model(ids)[0])

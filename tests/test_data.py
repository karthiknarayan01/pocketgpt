import pytest
import torch

from pocketgpt.data import load_token_ids, sample_batch, split_train_val
from pocketgpt.tokenizer import ByteTokenizer


def test_load_token_ids_reads_utf8_bytes(tmp_path):
    path = tmp_path / "corpus.txt"
    path.write_text("aé", encoding="utf-8")
    ids = load_token_ids(path, ByteTokenizer())
    assert ids.dtype == torch.long
    assert ids.tolist() == [97, 195, 169]


def test_split_is_a_single_contiguous_cut():
    ids = torch.arange(100)
    train, val = split_train_val(ids, val_fraction=0.1)
    assert train.tolist() == list(range(90))
    assert val.tolist() == list(range(90, 100))


def test_split_rejects_bad_fraction():
    with pytest.raises(ValueError):
        split_train_val(torch.arange(10), val_fraction=1.0)


def test_batch_shapes():
    x, y = sample_batch(torch.arange(1000), batch_size=8, context_length=16)
    assert x.shape == (8, 16)
    assert y.shape == (8, 16)


def test_target_is_input_shifted_by_one():
    # Each id equals its position here, so the next token is just the value plus one.
    x, y = sample_batch(torch.arange(1000), batch_size=8, context_length=16)
    assert torch.equal(y, x + 1)


def test_windows_never_run_past_the_end():
    ids = torch.arange(20)
    gen = torch.Generator().manual_seed(0)
    for _ in range(200):
        _, y = sample_batch(ids, batch_size=4, context_length=19, generator=gen)
        assert y.max().item() == 19


def test_too_short_corpus_raises():
    with pytest.raises(ValueError):
        sample_batch(torch.arange(5), batch_size=1, context_length=5)


def test_same_seed_gives_same_batch():
    ids = torch.arange(1000)
    a = sample_batch(ids, 4, 8, generator=torch.Generator().manual_seed(7))
    b = sample_batch(ids, 4, 8, generator=torch.Generator().manual_seed(7))
    assert torch.equal(a[0], b[0])

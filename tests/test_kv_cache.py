import pytest
import torch

from pocketgpt.bigram import BigramLanguageModel
from pocketgpt.cached_generate import generate_cached
from pocketgpt.cobpe import train_cobpe
from pocketgpt.cobpe_model import CoBPELanguageModel, generate_rows
from pocketgpt.generate import generate, write_text
from pocketgpt.kv_cache import KVCache, LayerCache
from pocketgpt.multi_head_attention import MultiHeadCausalSelfAttention
from pocketgpt.positions import make_position_encoding
from pocketgpt.tokenizer import ByteTokenizer
from pocketgpt.transformer import TransformerLanguageModel

CPU = torch.device("cpu")


def make_model(position="learned", norm="pre", context_length=16, vocab_size=50):
    torch.manual_seed(0)
    model = TransformerLanguageModel(
        vocab_size, embedding_dim=16, num_heads=4, context_length=context_length, num_layers=3, position=position, norm=norm
    )
    return model.eval()


def test_a_layer_cache_returns_everything_stored_so_far():
    cache = LayerCache(batch_size=2, num_heads=3, max_length=5, head_size=4, device=CPU, dtype=torch.float32)
    first, second = torch.randn(2, 3, 2, 4), torch.randn(2, 3, 1, 4)
    cache.append(first, first + 1)
    keys, values = cache.append(second, second + 1)
    assert cache.length == 3
    assert torch.equal(keys, torch.cat([first, second], dim=2))
    assert torch.equal(values, torch.cat([first, second], dim=2) + 1)


def test_a_layer_cache_refuses_more_than_it_holds():
    cache = LayerCache(1, 1, max_length=2, head_size=4, device=CPU, dtype=torch.float32)
    cache.append(torch.randn(1, 1, 2, 4), torch.randn(1, 1, 2, 4))
    with pytest.raises(ValueError):
        cache.append(torch.randn(1, 1, 1, 4), torch.randn(1, 1, 1, 4))


def test_reset_empties_every_layer():
    layers = [LayerCache(1, 1, 4, 2, CPU, torch.float32) for _ in range(3)]
    cache = KVCache(layers)
    for layer in layers:
        layer.append(torch.randn(1, 1, 3, 2), torch.randn(1, 1, 3, 2))
    cache.reset()
    assert cache.length == 0 and all(layer.length == 0 for layer in layers)


@pytest.mark.parametrize("pieces", [[1] * 7, [3, 1, 2, 1], [7]])
def test_attention_with_a_cache_matches_attention_over_the_whole_sequence(pieces):
    torch.manual_seed(0)
    layer = MultiHeadCausalSelfAttention(embedding_dim=12, num_heads=3, context_length=10).eval()
    with torch.no_grad():
        for p in layer.parameters():
            p.normal_(0, 1)  # big weights, so the weights differ a lot between positions
    x = torch.randn(2, 7, 12)
    cache = LayerCache(2, 3, 10, 4, CPU, torch.float32)
    outputs, start = [], 0
    for size in pieces:
        outputs.append(layer(x[:, start : start + size], cache))
        start += size
    assert torch.allclose(torch.cat(outputs, dim=1), layer(x), atol=1e-5)


@pytest.mark.parametrize("kind", ["learned", "sinusoidal"])
def test_position_vectors_can_start_anywhere(kind):
    encoding = make_position_encoding(kind, context_length=16, embedding_dim=8)
    assert torch.equal(encoding(5, start=4), encoding(9)[4:])


@pytest.mark.parametrize("position", ["learned", "sinusoidal", "none"])
@pytest.mark.parametrize("norm", ["pre", "post"])
def test_one_position_at_a_time_gives_the_same_scores_as_the_whole_sequence(position, norm):
    model = make_model(position, norm)
    ids = torch.randint(0, 50, (2, 12))
    full, _ = model(ids)
    cache = model.new_cache(batch_size=2)
    prefill, _ = model(ids[:, :5], cache=cache)
    steps = [model(ids[:, t : t + 1], cache=cache)[0] for t in range(5, 12)]
    assert torch.allclose(torch.cat([prefill, *steps], dim=1), full, atol=1e-5)
    assert cache.length == 12


def test_the_cache_matches_the_models_device_and_type():
    model = make_model()
    cache = model.new_cache(batch_size=3)
    assert len(cache.layers) == 3
    assert cache.layers[0].keys.shape == (3, 4, 16, 4)
    assert cache.layers[0].keys.dtype == model.token_embedding.weight.dtype


def test_cached_writing_gives_the_same_text_as_the_plain_loop_inside_the_window():
    model = make_model(context_length=32)
    prompt = torch.randint(0, 50, (2, 5))
    plain = generate(model, prompt, 27, generator=torch.Generator().manual_seed(1), context_length=32)
    cached = generate_cached(model, prompt, 27, generator=torch.Generator().manual_seed(1))
    assert torch.equal(plain, cached)


def reference_with_refills(model, prompt, max_new_tokens, generator):
    """The cached loop's windows, run without a cache: the window grows, and restarts from its last half when full."""
    window_size, half = model.context_length, model.context_length // 2
    ids = prompt
    start = max(0, ids.shape[1] - window_size)
    for _ in range(max_new_tokens):
        logits, _ = model(ids[:, start:])
        probs = torch.softmax(logits[:, -1].float(), dim=-1)
        ids = torch.cat([ids, torch.multinomial(probs, 1, generator=generator)], dim=1)
        if ids.shape[1] - start > window_size:
            start = ids.shape[1] - half
    return ids


def test_past_the_window_the_cache_restarts_from_the_last_half():
    model = make_model(context_length=8)
    prompt = torch.randint(0, 50, (1, 3))
    cached = generate_cached(model, prompt, 30, generator=torch.Generator().manual_seed(2))
    expected = reference_with_refills(model, prompt, 30, torch.Generator().manual_seed(2))
    assert cached.shape == (1, 33)
    assert torch.equal(cached, expected)


def test_a_prompt_longer_than_the_window_is_cut_to_its_last_tokens():
    model = make_model(context_length=8)
    prompt = torch.randint(0, 50, (1, 20))
    out = generate_cached(model, prompt, 5, generator=torch.Generator().manual_seed(0))
    assert out.shape == (1, 25) and torch.equal(out[:, :20], prompt)


def test_cached_writing_rejects_a_non_positive_temperature():
    with pytest.raises(ValueError):
        generate_cached(make_model(), torch.tensor([[1]]), 3, temperature=0.0)


@pytest.fixture(scope="module")
def cobpe():
    tokenizer = train_cobpe("On the table. The cat sat on the mat. I don't know.\n" * 20, vocab_size=300)
    torch.manual_seed(0)
    model = CoBPELanguageModel(
        tokenizer.vocab_size, tokenizer.group_sizes, 16, 4, 32, num_layers=2, tie_embeddings=True
    ).eval()
    return tokenizer, model


def test_a_cobpe_model_gives_the_same_hidden_states_with_a_cache(cobpe):
    tokenizer, model = cobpe
    rows = torch.tensor(tokenizer.encode("On the table. The cat sat."))[None]
    full = model.hidden_states(rows)
    cache = model.new_cache(1)
    parts = [model.hidden_states(rows[:, :2], cache)] + [
        model.hidden_states(rows[:, t : t + 1], cache) for t in range(2, rows.shape[1])
    ]
    assert torch.allclose(torch.cat(parts, dim=1), full, atol=1e-5)


def test_cached_cobpe_writing_matches_the_plain_cobpe_loop(cobpe):
    tokenizer, model = cobpe
    prompt = torch.tensor(tokenizer.encode("The cat"))[None]
    plain = generate_rows(model, prompt, 20, generator=torch.Generator().manual_seed(3))
    cached = generate_cached(model, prompt, 20, generator=torch.Generator().manual_seed(3))
    assert torch.equal(plain, cached)


def test_write_text_gives_the_same_text_with_and_without_the_cache():
    model = make_model(context_length=64, vocab_size=256)
    torch.manual_seed(5)
    with_cache = write_text(model, ByteTokenizer(), "hello", 30, CPU, use_cache=True)
    torch.manual_seed(5)
    without = write_text(model, ByteTokenizer(), "hello", 30, CPU, context_length=64, use_cache=False)
    assert with_cache == without


def test_the_bigram_model_has_nothing_to_cache_and_still_writes():
    model = BigramLanguageModel(vocab_size=256, embedding_dim=8)
    assert write_text(model, ByteTokenizer(), "hi", 10, CPU).startswith("hi")

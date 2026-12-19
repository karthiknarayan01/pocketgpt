import json
import threading
import urllib.error
import urllib.request

import pytest
import torch

from pocketgpt.batched_generate import Request, generate_batch, pad_left
from pocketgpt.cached_generate import generate_cached
from pocketgpt.cobpe import train_cobpe
from pocketgpt.cobpe_model import CoBPELanguageModel
from pocketgpt.server import BatchingEngine, iterate, make_server, new_text
from pocketgpt.tokenizer import ByteTokenizer
from pocketgpt.transformer import TransformerLanguageModel

GREEDY = 1e-4  # so low that every draw is the top token, which makes batched and single runs comparable


def make_model(context_length=32, vocab_size=256, position="learned"):
    torch.manual_seed(0)
    model = TransformerLanguageModel(
        vocab_size, embedding_dim=32, num_heads=4, context_length=context_length, num_layers=2, position=position
    )
    with torch.no_grad():
        model.unembedding.weight.normal_(0, 1)  # sharp predictions, so the top token is never a near tie
    return model.eval()


def run_batch(model, requests):
    """Collect generate_batch's output per request."""
    out = [[] for _ in requests]
    for step in generate_batch(model, requests):
        for i, token in enumerate(step):
            if token is not None:
                out[i].append(token)
    return [torch.stack(tokens) if tokens else None for tokens in out]


def test_pad_left_lines_up_the_ends():
    batch, padding = pad_left([torch.tensor([1, 2, 3]), torch.tensor([7])])
    assert batch.tolist() == [[1, 2, 3], [0, 0, 7]]
    assert padding.tolist() == [[False, False, False], [True, True, False]]


@pytest.mark.parametrize("position", ["learned", "sinusoidal"])
def test_a_padded_row_sees_exactly_what_it_would_see_alone(position):
    model = make_model(position=position)
    short, long = torch.tensor([5, 6]), torch.tensor([1, 2, 3, 4, 5])
    batch, padding = pad_left([long, short])
    cache = model.new_cache(2)
    batched = model.hidden_states(batch, cache=cache, padding=padding)[:, -1]
    alone = model.hidden_states(short[None])[:, -1]
    assert torch.allclose(batched[1], alone[0], atol=1e-5)
    assert torch.isfinite(model.hidden_states(batch, cache=model.new_cache(2), padding=padding)).all()


def test_every_row_of_a_batch_writes_what_it_would_write_alone():
    model = make_model(context_length=32)
    prompts = [torch.tensor([1, 2, 3, 4, 5, 6]), torch.tensor([9]), torch.tensor([3, 3, 3])]
    lengths = [10, 4, 7]  # rows finish at different steps
    batched = run_batch(model, [Request(p, n, GREEDY) for p, n in zip(prompts, lengths)])
    for prompt, n, tokens in zip(prompts, lengths, batched):
        alone = generate_cached(model, prompt[None], n, temperature=GREEDY)[0, len(prompt) :]
        assert torch.equal(tokens, alone)


def test_rows_of_the_same_length_keep_matching_past_the_window():
    model = make_model(context_length=8)
    requests = [Request(torch.tensor([1, 2, 3]), 30, GREEDY), Request(torch.tensor([4, 5, 6]), 25, GREEDY)]
    batched = run_batch(model, requests)
    for request, tokens in zip(requests, batched):
        alone = generate_cached(model, request.prompt[None], request.max_new_tokens, temperature=GREEDY)
        assert torch.equal(tokens, alone[0, len(request.prompt) :])


def test_a_padded_row_restarts_its_window_early_but_keeps_writing():
    # Row 1 has 2 slots of padding, so the cache is full when it has written
    # only 6 real tokens. Up to then it matches writing alone.
    model = make_model(context_length=8)
    requests = [Request(torch.tensor([1, 2, 3]), 30, GREEDY), Request(torch.tensor([4]), 25, GREEDY)]
    batched = run_batch(model, requests)
    assert [len(t) for t in batched] == [30, 25]
    alone = generate_cached(model, torch.tensor([[4]]), 25, temperature=GREEDY)[0, 1:]
    assert torch.equal(batched[1][:6], alone[:6])


def test_a_request_for_zero_tokens_gets_nothing():
    model = make_model()
    out = run_batch(model, [Request(torch.tensor([1]), 0), Request(torch.tensor([2]), 3)])
    assert out[0] is None and len(out[1]) == 3


def test_each_row_uses_its_own_temperature():
    model = make_model()
    requests = [Request(torch.tensor([1]), 50, GREEDY), Request(torch.tensor([1]), 50, 5.0)]
    greedy, hot = run_batch(model, requests)
    assert torch.equal(greedy, generate_cached(model, torch.tensor([[1]]), 50, temperature=GREEDY)[0, 1:])
    assert not torch.equal(greedy, hot)


def test_a_cobpe_batch_writes_rows():
    tokenizer = train_cobpe("On the table. The cat sat on the mat.\n" * 20, vocab_size=300)
    torch.manual_seed(0)
    model = CoBPELanguageModel(tokenizer.vocab_size, tokenizer.group_sizes, 16, 4, 32, tie_embeddings=True).eval()
    prompts = [torch.tensor(tokenizer.encode(t)) for t in ("The cat", "On")]
    out = run_batch(model, [Request(p, 5) for p in prompts])
    assert [t.shape for t in out] == [(5, 9), (5, 9)]
    assert all(isinstance(tokenizer.decode(t.tolist()), str) for t in out)


def test_new_text_holds_back_half_a_character():
    tokenizer = ByteTokenizer()
    e_acute = list("é".encode("utf-8"))  # two bytes
    assert new_text(tokenizer, [ord("a"), e_acute[0]], "") == "a"
    assert new_text(tokenizer, [ord("a"), *e_acute], "a") == "é"


@pytest.fixture
def server():
    engine = BatchingEngine(make_model(context_length=64), ByteTokenizer(), max_batch_size=4, batch_wait=0.2)
    httpd = make_server(engine, port=0, max_tokens_limit=100)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}", engine
    httpd.shutdown()
    httpd.server_close()


def post(url, body):
    request = urllib.request.Request(f"{url}/generate", data=json.dumps(body).encode(), method="POST")
    with urllib.request.urlopen(request) as response:
        return response.headers.get("Content-Type"), response.read().decode("utf-8")


def test_the_server_streams_events_and_a_final_count(server):
    url, _ = server
    content_type, body = post(url, {"prompt": "hi", "max_tokens": 12})
    assert content_type == "text/event-stream"
    events = [block for block in body.split("\n\n") if block]
    assert events[-1].startswith("event: done")
    assert json.loads(events[-1].split("data: ")[1]) == {"tokens": 12}
    assert all(e.startswith("event: message") for e in events[:-1])


def test_the_server_can_answer_in_one_piece(server):
    url, _ = server
    content_type, body = post(url, {"prompt": "hi", "max_tokens": 5, "stream": False})
    assert content_type == "application/json"
    assert json.loads(body)["tokens"] == 5


def test_requests_that_arrive_together_share_a_batch(server):
    url, engine = server
    results = []
    threads = [
        threading.Thread(target=lambda: results.append(post(url, {"prompt": "x", "max_tokens": 8, "stream": False})))
        for _ in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(results) == 4
    assert engine.batch_sizes() == {4: 1}


def test_the_server_refuses_bad_requests(server):
    url, _ = server
    for body in ({"max_tokens": 1000}, {"temperature": 0}, {"max_tokens": "many"}):
        with pytest.raises(urllib.error.HTTPError) as error:
            post(url, body)
        assert error.value.code == 400


def test_the_demo_page_is_served_at_the_root(server):
    url, _ = server
    with urllib.request.urlopen(url + "/") as response:
        assert response.headers.get("Content-Type").startswith("text/html")
        assert b"/generate" in response.read()


def test_health_and_stats(server):
    url, _ = server
    with urllib.request.urlopen(f"{url}/health") as response:
        assert json.load(response) == {"ok": True}
    post(url, {"max_tokens": 2, "stream": False})
    with urllib.request.urlopen(f"{url}/stats") as response:
        assert json.load(response)["requests"] == 1


def test_an_error_in_the_engine_reaches_the_client():
    class Broken(torch.nn.Module):
        context_length = 8

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))

        def new_cache(self, batch_size):
            raise RuntimeError("model is broken")

    engine = BatchingEngine(Broken(), ByteTokenizer(), batch_wait=0.0)
    pieces = list(iterate(engine.submit("hi", 3, 1.0)))
    assert pieces == [{"error": "model is broken"}]

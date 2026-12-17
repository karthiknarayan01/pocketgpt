"""An HTTP server that streams text back as it's written, and batches requests that arrive together.

    POST /generate   {"prompt": "*MOT:\\t", "max_tokens": 200, "temperature": 0.8, "stream": true}
    GET  /           a web page to try the model in a browser (pocketgpt/demo.html)
    GET  /health     {"ok": true}
    GET  /stats      how many requests and batches so far, and the batch sizes

Two kinds of threads:

    request threads   one per connection (ThreadingHTTPServer). Each one
                      reads its request, hands it to the engine, then waits
                      for text and writes it to its client.
    engine thread     exactly one. It owns the model, so the model is only
                      ever used from one thread.

How requests become a batch:

    1. The engine waits for a first request.
    2. It keeps collecting for up to batch_wait seconds, or until it has
       max_batch_size requests.
    3. It writes all of them together with generate_batch. After every step,
       each request's new text goes on that request's own queue, and its
       request thread sends it straight away.
    4. When the batch is done, it goes back to 1.

A request that arrives while a batch is running waits for the next batch.
Letting new requests join a running batch ("continuous batching") would
mean padding them into a cache that's already part-filled. That isn't done
here.

Streaming uses server-sent events: each piece of text is one line
"data: {...}" followed by a blank line. Browsers and curl both read it as
it comes.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from torch import nn

from pocketgpt.batched_generate import Request, generate_batch

DONE = object()  # put on a request's queue after its last piece of text
DEMO_PAGE = Path(__file__).with_name("demo.html")


@dataclass
class PendingRequest:
    """A request the engine hasn't finished. `pieces` gets text strings, then an error dict or DONE."""

    prompt: str
    max_tokens: int
    temperature: float
    pieces: queue.Queue = field(default_factory=queue.Queue)
    tokens: int = 0


class BatchingEngine:
    """Runs the model on its own thread and writes queued requests in batches.

    Args:
        model: a transformer or CoBPE model, in eval mode, already on its device.
        tokenizer: the model's tokenizer.
        max_batch_size: the most requests written side by side.
        batch_wait: seconds to keep collecting requests after the first one.
    """

    def __init__(self, model: nn.Module, tokenizer, max_batch_size: int = 8, batch_wait: float = 0.02) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_batch_size = max_batch_size
        self.batch_wait = batch_wait
        self.device = next(model.parameters()).device
        self.waiting: queue.Queue[PendingRequest] = queue.Queue()
        self._batch_sizes: Counter[int] = Counter()
        self._stats_lock = threading.Lock()  # request threads read the counts while the engine writes them
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, prompt: str, max_tokens: int, temperature: float) -> PendingRequest:
        """Queue a request and return it. Read its text from `pending.pieces`."""
        pending = PendingRequest(prompt, max_tokens, temperature)
        self.waiting.put(pending)
        return pending

    def batch_sizes(self) -> dict[int, int]:
        """How many batches of each size have been written so far."""
        with self._stats_lock:
            return dict(sorted(self._batch_sizes.items()))

    def _run(self) -> None:
        while True:
            batch = self._collect()
            with self._stats_lock:
                self._batch_sizes[len(batch)] += 1
            try:
                self._write(batch)
            except Exception as error:  # report it to every client instead of killing the thread
                for pending in batch:
                    pending.pieces.put({"error": str(error)})

    def _collect(self) -> list[PendingRequest]:
        """Wait for one request, then take whatever else arrives within batch_wait, up to max_batch_size."""
        batch = [self.waiting.get()]
        deadline = time.monotonic() + self.batch_wait
        while len(batch) < self.max_batch_size:
            left = deadline - time.monotonic()
            if left <= 0:
                break
            try:
                batch.append(self.waiting.get(timeout=left))
            except queue.Empty:
                break
        return batch

    def _write(self, batch: list[PendingRequest]) -> None:
        """Write the batch, sending each request's new text after every step."""
        requests = [
            Request(torch.tensor(self.tokenizer.encode(p.prompt or "\n")), p.max_tokens, p.temperature) for p in batch
        ]
        written: list[list] = [[] for _ in batch]
        sent = [""] * len(batch)
        for step in generate_batch(self.model, requests):
            for i, token in enumerate(step):
                if token is None:
                    continue
                written[i].append(token.tolist())
                batch[i].tokens += 1
                piece = new_text(self.tokenizer, written[i], sent[i])
                if piece:
                    sent[i] += piece
                    batch[i].pieces.put(piece)
                if batch[i].tokens == batch[i].max_tokens:
                    batch[i].pieces.put(DONE)
        for pending in batch:
            if pending.max_tokens == 0:
                pending.pieces.put(DONE)


def new_text(tokenizer, tokens: list, already_sent: str) -> str:
    """The part of the decoded tokens that hasn't been sent yet.

    A token can end halfway through a character: "é" is two bytes, and BPE
    may write them as two tokens. Decoding then ends in the replacement
    character "�". That piece is held back until the rest of the character
    arrives, so the client never sees a broken character that later changes.
    """
    text = tokenizer.decode(tokens)
    if text.endswith("�"):
        text = text.rstrip("�")
    return text[len(already_sent) :] if text.startswith(already_sent) else ""


def make_handler(engine: BatchingEngine, max_tokens_limit: int):
    """Build the request handler class, bound to one engine."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/":
                body = DEMO_PAGE.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/health":
                self._send_json(200, {"ok": True})
            elif self.path == "/stats":
                sizes = engine.batch_sizes()
                requests = sum(size * count for size, count in sizes.items())
                self._send_json(200, {"requests": requests, "batches": sum(sizes.values()), "batch_sizes": sizes})
            else:
                self._send_json(404, {"error": f"no such path {self.path}"})

        def do_POST(self) -> None:
            if self.path != "/generate":
                self._send_json(404, {"error": f"no such path {self.path}"})
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                prompt = str(body.get("prompt", ""))
                max_tokens = int(body.get("max_tokens", 100))
                temperature = float(body.get("temperature", 1.0))
                stream = bool(body.get("stream", True))
            except (ValueError, TypeError) as error:
                self._send_json(400, {"error": f"bad request: {error}"})
                return
            if not 0 <= max_tokens <= max_tokens_limit:
                self._send_json(400, {"error": f"max_tokens must be from 0 to {max_tokens_limit}"})
                return
            if temperature <= 0:
                self._send_json(400, {"error": "temperature must be above 0"})
                return

            pending = engine.submit(prompt, max_tokens, temperature)
            if stream:
                self._stream(pending)
            else:
                self._send_whole(pending)

        def _stream(self, pending: PendingRequest) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            try:
                for piece in iterate(pending):
                    if isinstance(piece, dict):
                        self._event("error", piece)
                        return
                    self._event("message", {"text": piece})
                self._event("done", {"tokens": pending.tokens})
            except (BrokenPipeError, ConnectionResetError):
                # The client went away, for example the demo's Stop button.
                # The engine still finishes this request with its batch.
                return

        def _send_whole(self, pending: PendingRequest) -> None:
            pieces = list(iterate(pending))
            errors = [p for p in pieces if isinstance(p, dict)]
            if errors:
                self._send_json(500, errors[0])
            else:
                self._send_json(200, {"text": "".join(pieces), "tokens": pending.tokens})

        def _event(self, name: str, data: dict) -> None:
            self.wfile.write(f"event: {name}\ndata: {json.dumps(data)}\n\n".encode("utf-8"))
            self.wfile.flush()

        def _send_json(self, status: int, data: dict) -> None:
            body = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:
            pass  # one line per request would drown out everything else

    return Handler


def iterate(pending: PendingRequest):
    """Yield a request's text pieces as the engine produces them, ending at DONE or after an error."""
    while True:
        piece = pending.pieces.get()
        if piece is DONE:
            return
        yield piece
        if isinstance(piece, dict):
            return


def make_server(
    engine: BatchingEngine, host: str = "127.0.0.1", port: int = 8000, max_tokens_limit: int = 2000
) -> ThreadingHTTPServer:
    """An HTTP server for `engine`. Call serve_forever() on it. Port 0 picks a free port."""
    server = ThreadingHTTPServer((host, port), make_handler(engine, max_tokens_limit))
    server.daemon_threads = True
    return server

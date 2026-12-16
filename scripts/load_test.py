"""Send many requests to a running server at once and measure how it copes.

    python scripts/load_test.py --clients 8 --tokens 200
    python scripts/load_test.py --url http://localhost:8080 --clients 32

Each client sends one streaming request. Prints, over all clients:

    time to first token   how long a client waited before any text came back
    total time            how long a client waited for all of its text
    throughput            new tokens per second, counted over all clients

Run it against servers started with different --max-batch-size values to
see what batching buys.
"""

from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
import urllib.request


def main() -> None:
    """Start every client at once, wait for all of them, then print the numbers."""
    args = parse_args()
    results: list[dict] = []
    lock = threading.Lock()

    def client() -> None:
        result = one_request(args.url, args.prompt, args.tokens, args.temperature)
        with lock:
            results.append(result)

    started = time.perf_counter()
    threads = [threading.Thread(target=client) for _ in range(args.clients)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    elapsed = time.perf_counter() - started

    first = [r["first_token"] for r in results]
    total = [r["total"] for r in results]
    tokens = sum(r["tokens"] for r in results)
    print(f"{args.clients} clients, {args.tokens} tokens each")
    print(f"time to first token: median {statistics.median(first):.2f} s, worst {max(first):.2f} s")
    print(f"total time:          median {statistics.median(total):.2f} s, worst {max(total):.2f} s")
    print(f"throughput:          {tokens / elapsed:.1f} tokens/s over {elapsed:.1f} s")
    with urllib.request.urlopen(f"{args.url}/stats") as response:
        print(f"server batch sizes:  {json.load(response)['batch_sizes']}")


def one_request(url: str, prompt: str, tokens: int, temperature: float) -> dict:
    """Send one streaming request and time it. Returns first_token and total in seconds, and the token count."""
    body = json.dumps({"prompt": prompt, "max_tokens": tokens, "temperature": temperature}).encode("utf-8")
    request = urllib.request.Request(f"{url}/generate", data=body, headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    first_token, count, event = None, 0, None
    with urllib.request.urlopen(request) as response:
        for raw in response:
            line = raw.decode("utf-8").rstrip("\n")
            if line.startswith("event: "):
                event = line[len("event: ") :]
            elif line.startswith("data: "):
                data = json.loads(line[len("data: ") :])
                if event == "message" and first_token is None:
                    first_token = time.perf_counter() - started
                elif event == "done":
                    count = data["tokens"]
                elif event == "error":
                    raise RuntimeError(data["error"])
    total = time.perf_counter() - started
    return {"first_token": total if first_token is None else first_token, "total": total, "tokens": count}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--clients", type=int, default=8, help="requests sent at the same time")
    parser.add_argument("--tokens", type=int, default=200, help="max_tokens for every request")
    parser.add_argument("--prompt", default="*MOT:\t")
    parser.add_argument("--temperature", type=float, default=1.0)
    return parser.parse_args()


if __name__ == "__main__":
    main()

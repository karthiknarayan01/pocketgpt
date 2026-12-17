"""Serve a trained model over HTTP, streaming text and batching requests that arrive together.

    python scripts/serve.py --checkpoint runs/12m/best.pt
    python scripts/serve.py --checkpoint runs/12m/int8.pt --port 8080 --max-batch-size 16

Then, from another terminal:

    curl -N localhost:8000/generate -d '{"prompt": "*MOT:\\t", "max_tokens": 100}'
    curl localhost:8000/generate -d '{"prompt": "The ", "max_tokens": 50, "stream": false}'
    curl localhost:8000/stats

See pocketgpt/server.py for how it works.
"""

from __future__ import annotations

import argparse

from scripts.sample import load_model
from scripts.train import pick_device
from pocketgpt.server import BatchingEngine, make_server


def main() -> None:
    """Load the model, start the engine thread, and serve until stopped with Ctrl-C."""
    args = parse_args()
    device = pick_device()
    model, _, tokenizer = load_model(args.checkpoint, device)
    engine = BatchingEngine(model, tokenizer, args.max_batch_size, args.batch_wait_ms / 1000)
    server = make_server(engine, args.host, args.port, args.max_tokens_limit)
    print(f"serving {args.checkpoint} on http://{args.host}:{server.server_port} ({device})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="a .pt file saved by scripts/train.py or scripts/quantize.py")
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to accept connections from other machines")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-batch-size", type=int, default=8, help="the most requests written side by side")
    parser.add_argument(
        "--batch-wait-ms", type=float, default=20, help="how long to keep collecting requests after the first one"
    )
    parser.add_argument("--max-tokens-limit", type=int, default=2000, help="the largest max_tokens a client may ask for")
    return parser.parse_args()


if __name__ == "__main__":
    main()

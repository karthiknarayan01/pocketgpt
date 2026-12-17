# pocketgpt

A 12.7M-parameter GPT built from scratch in PyTorch and trained on a laptop for $0. It matches BabyLM's 98M GPT-2 baseline, and it ships with a KV cache, int8 weights and a streaming, batching server.

## Results

BabyLM 2026 Strict-Small (10M words), full test sets, scored by BabyLM's own evaluation pipeline:

| model | parameters | BLiMP | supplement | EWoK | entity tracking | COMPS |
|---|---|---|---|---|---|---|
| GPT-2 baseline | 98M | 65.23 | 57.25 | 50.63 | 19.10 | 51.81 |
| **pocketgpt, bytes** | **12.7M** | **65.32** | **59.78** | 50.64 | **26.79** | 50.38 |
| pocketgpt, BPE | 12.1M | 65.21 | 55.71 | **53.03** | 17.64 | **51.82** |

- **Trained on an M1 Pro** in 10 hours.
- **KV cache:** 9.6× faster generation on the M1 Pro's GPU.
- **int8:** 4× smaller (50.8 → 12.9 MB) for +0.0001 bits per byte.
- **Batched serving:** 4.1× the throughput with 8 clients, and first text in 0.07 s instead of 3.36 s.
- **Three tokenizers compared:** bytes, BPE and CoBPE (COLM 2026).

## Quick start

```bash
pip install -e ".[dev]" && pytest
scripts/prepare_babylm.sh ~/Downloads/babylm     # BabyLM train and dev files
scripts/train_12m.sh                             # writes runs/12m/best.pt
PYTHONPATH=. python scripts/serve.py --checkpoint runs/12m/best.pt   # then open http://localhost:8000
```

The model, the tokenizers, the inference stack, the full results and every command are in [ARCHITECTURE.md](ARCHITECTURE.md). The project was built one PR at a time, and each [PR](../../pulls?q=is%3Apr) explains its piece step by step.

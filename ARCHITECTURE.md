# Architecture

How pocketgpt is put together, the full results, and how to run every part. The [README](README.md) has the short version. Each PR's description works through its idea step by step.

## The model

A decoder-only transformer in the GPT-2 shape, written from scratch in PyTorch.

```
token ids (B, T)
  -> token embedding + learned position embedding     (B, T, C)
  -> L blocks, each:
       x = x + attention(layer_norm(x))                causal, N heads of size C / N
       x = x + feed_forward(layer_norm(x))             C -> 4C -> C, exact GELU
  -> layer_norm -> unembedding                         (B, T, V) scores for the next token
```

| setting | byte run | BPE and CoBPE runs |
|---|---|---|
| C, heads, blocks | 384, 6, 7 | 384, 6, 5 |
| window | 256 tokens | 256 tokens |
| vocabulary | 256 bytes | 8,192 |
| embeddings | separate | tied (one matrix for in and out) |
| parameters | 12.7M | 12.1M and 12.2M |
| steps of 32 × 256 tokens | 66,000 | 21,000 and 15,000 |

All three runs see the same 540M bytes of text, about 10 passes over the 10M-word training set. Training uses AdamW at a peak learning rate of 1e-3, 1,000 warm-up steps, cosine decay, gradient clipping and dropout 0.1. Checkpoints are written atomically, and a run can resume with `--resume`. The byte run took 10.3 hours on an M1 Pro.

## Tokenizers

| tokenizer | file | bytes per position (dev) | what it is |
|---|---|---|---|
| bytes | `tokenizer.py` | 1 | every byte is a token, so there's never an unknown token |
| BPE | `bpe.py` | 3.09 | byte-level BPE, 8,192 tokens, learned from the training text only (#12) |
| CoBPE | `cobpe.py` | 4.41 | a base token plus 8 modifiers: space, capitals, prepositions, determiners, punctuation ([Reif et al., COLM 2026](https://arxiv.org/abs/2610.05597)), #13 |

CoBPE puts "On the table." in one position instead of BPE's four. Its model adds the 8 modifier embeddings to the base's embedding on the way in. On the way out it predicts the base, then each modifier given that base, with a gated head (#14).

Tokenizers can't be compared on loss per token, since their tokens cover different amounts of text. So every run also reports **bits per byte**: the total loss in bits divided by the bytes of text it covers (#12).

## Inference

| piece | file | what it does |
|---|---|---|
| KV cache | `kv_cache.py`, `cached_generate.py` | Keeps every block's keys and values, so each new token runs one position instead of the whole window (#16). Past the window, it restarts from the last half. |
| int8 weights | `quantize.py` | Every weight matrix stored as int8 with one float scale per row. Tied embeddings stay tied (#17). |
| batching | `batched_generate.py` | Writes many prompts at once. Short prompts are padded on the left, padded slots are masked, and positions count real tokens only. Rows that finish are dropped (#18). |
| server | `server.py`, `demo.html` | An HTTP server: one engine thread owns the model and groups requests that arrive within 20 ms. Text streams back as server-sent events. Serves a browser demo at `/` (#18, #20). |
| export | `hf_export.py`, `hf_window_model.py` | Writes the model out as a Hugging Face GPT-2 and the tokenizer as a Hugging Face fast tokenizer with the same ids. Inputs longer than the window are scored on their last 256 tokens (#19, #21). |

int8 makes the weights 4× smaller, not faster. The Mac's GPU has no int8 matrix multiply, so each forward turns the weights back into float32.

## Results

### BabyLM Strict-Small, full test sets

Scored by BabyLM's own [evaluation pipeline](https://github.com/babylm-org/babylm-eval) at temperature 1. CoBPE can't be exported to Hugging Face, so it's scored on BLiMP and the supplement with `score_blimp.py`, which gives exactly the pipeline's numbers (#19). The baseline's scores are the BabyLM 2026 leaderboard's, as reported in [Looped GPT-BERT](https://arxiv.org/abs/2609.09691), Table 4. Its size is the one on its [Hugging Face page](https://huggingface.co/BabyLM-community/BabyLM-2026-Baseline-GPT2-Strict).

| model | parameters | bits per byte (dev) | BLiMP | supplement | EWoK | entity tracking | COMPS |
|---|---|---|---|---|---|---|---|
| GPT-2 baseline | 98M | | 65.23 | 57.25 | 50.63 | 19.10 | 51.81 |
| bytes | 12.7M | 1.650 | **65.32** | **59.78** | 50.64 | **26.79** | 50.38 |
| BPE, 8k | 12.1M | **1.549** | 65.21 | 55.71 | **53.03** | 17.64 | **51.82** |
| CoBPE, 8k | 12.2M | 1.594 | 63.43 | 57.86 | | | |

Entity-tracking passages are often longer than the window. Our models see each passage's last 256 tokens, and the baseline sees 512. Each model was trained once with one seed, so differences under about half a point on BLiMP aren't meaningful.

### Which tokenizer

- **BPE predicts the text best:** 1.549 bits per byte, 6% below bytes.
- **The downstream tasks split.** Bytes lead on the supplement and entity tracking. BPE leads on EWoK and COMPS. BLiMP is a tie.
- **CoBPE uses 30% fewer positions than BPE but doesn't beat it at this size.** It's between the two on bits per byte, and about 2 points behind both on BLiMP.

### int8

On the first 500,000 dev predictions. The BLiMP column uses BabyLM's fast set, 13,400 pairs.

| model | float32 | int8 | bits per byte, float32 -> int8 | BLiMP, float32 -> int8 |
|---|---|---|---|---|
| bytes | 50.8 MB | 12.9 MB | 1.6206 -> 1.6207 | 65.50 -> 65.64 |
| BPE | 48.4 MB | 12.3 MB | 1.5021 -> 1.5022 | 65.66 -> 65.70 |
| CoBPE | 48.9 MB | 12.4 MB | 1.5326 -> 1.5327 | 63.75 -> 63.78 |

One scale per matrix instead of per row costs a little more: 1.6213 bits per byte on the byte model.

### Speed

| | without | with | |
|---|---|---|---|
| KV cache, 8 × 1,000 tokens, M1 Pro GPU | 86 tokens/s | 821 tokens/s | 9.6× faster |
| KV cache, 1,000 tokens, 2-core CPU | 22 tokens/s | 166 tokens/s | 7.5× faster |
| batched serving, 8 clients, 2-core CPU | 112 tokens/s | 462 tokens/s | 4.1× the throughput |

With batching, the median time to the first text also fell from 3.36 s to 0.07 s.

## How it was built

| PR | what it adds | what it showed |
|---|---|---|
| #1 | a byte-level bigram model, data loading, the training loop | validation loss 2.510 |
| #2 | one head of causal self-attention | 2.486. Attention needs its weights started at size 1 or it stalls |
| #3 | learned and sine-wave position encodings | 2.348. Attention can't tell order on its own |
| #4 | multi-head attention | 2.021 |
| #5 | a feed-forward layer after attention | 1.848 |
| #6 | residual connections | 1.818 |
| #7 | layer norm, pre and post | 1.808 |
| #8 | stacking blocks | 1.630 with 6 blocks |
| #9 | warm-up, cosine decay, gradient clipping | 1.547 |
| #10 | dropout, checkpoints, a 12.7M run on a laptop GPU | 1.144 in 10.3 hours |
| #11 | BLiMP scoring, the way BabyLM's pipeline does it | |
| #12 | byte-level BPE, tied embeddings, bits per byte | 3.09 bytes per token |
| #13 | the CoBPE tokenizer | 29.9% fewer positions than BPE |
| #14 | the CoBPE model | |
| #16 | a KV cache | 7.5× faster writing |
| #17 | int8 weights | 3.95× smaller |
| #18 | a streaming, batching HTTP server | 4.1× the throughput |
| #19 | Hugging Face export and BabyLM's pipeline | the same numbers as our scorer |
| #20 | a web demo | |
| #21 | scoring inputs longer than the window | |

Losses up to #10 are nats per byte on the full dev set. Up to #9 they come from short runs on the CPU.

## Running everything

```bash
pip install -e ".[dev,hf]"
pytest

# Data: the six *.train.txt files of BabyLM-community/BabyLM-2026-Strict-Small
# and the six *.dev files of BabyLM-community/BabyLM-dev, in one folder.
scripts/prepare_babylm.sh ~/Downloads/babylm

# Train. Each run saves to runs/<name>/ and resumes with --resume.
caffeinate -is scripts/train_12m.sh          # bytes
caffeinate -is scripts/train_12m_bpe.sh      # BPE
caffeinate -is scripts/train_12m_cobpe.sh    # CoBPE
PYTHONPATH=. python scripts/train_tokenizer.py --kind cobpe --data data/babylm_strict_small_train.txt --out tokenizers/cobpe_babylm_8k.json

# Score, write, shrink, time.
PYTHONPATH=. python scripts/score_blimp.py --checkpoint runs/12m/best.pt --data <folder of BLiMP *.jsonl>
PYTHONPATH=. python scripts/sample.py --checkpoint runs/12m/best.pt --prompt "*MOT:	"
PYTHONPATH=. python scripts/quantize.py --checkpoint runs/12m/best.pt --val-data data/babylm_dev.txt --out runs/12m/int8.pt
PYTHONPATH=. python scripts/generation_speed.py --checkpoint runs/12m/best.pt --tokens 1000 --batch-size 8

# Serve, then open http://localhost:8000 or call POST /generate.
PYTHONPATH=. python scripts/serve.py --checkpoint runs/12m/best.pt
curl -N localhost:8000/generate -d '{"prompt": "*MOT:\t", "max_tokens": 200, "temperature": 0.8}'
PYTHONPATH=. python scripts/load_test.py --clients 8 --tokens 100

# BabyLM's pipeline. Download its data first, as babylm-eval's README describes.
PYTHONPATH=. python scripts/export_hf.py --checkpoint runs/12m/best.pt --out hf/pocketgpt-12m
scripts/run_babylm_pipeline.sh hf/pocketgpt-12m ~/babylm-eval/strict
```

## Layout

```
pocketgpt/
  tokenizer.py  bpe.py  cobpe.py                         bytes, BPE, CoBPE
  attention.py  multi_head_attention.py  positions.py
  feed_forward.py  layer_norm.py  block.py               the parts of a block
  transformer.py  cobpe_model.py  modifiers.py           the models
  data.py  loss.py  training.py  checkpoint.py           training
  blimp.py                                               BLiMP scoring
  generate.py  kv_cache.py  cached_generate.py
  batched_generate.py                                    writing text
  quantize.py  server.py  demo.html
  hf_export.py  hf_window_model.py                       inference, serving, export
scripts/                                                 everything you run
tests/                                                   one test file per module
```

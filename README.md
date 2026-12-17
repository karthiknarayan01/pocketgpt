# decoder-from-scratch

A decoder-only language model built up one piece at a time in PyTorch, trained on a laptop, and taken all the way to serving. Every piece came in its own PR, with a write-up of why it's there and what it changed.

It's trained on [BabyLM](https://babylm.github.io/) Strict-Small: about 10M words of child-directed speech, conversation, children's stories and simple Wikipedia, roughly the amount of language a child hears in its first years. The 12.7M-parameter byte-level model matches the official GPT-2 baseline on BLiMP and EWoK with an eighth of its parameters, and beats it on the BLiMP supplement and entity tracking. It trained for 10 hours on an M1 Pro, at no cost.

## Results

Strict-Small track, full test sets, scored by BabyLM's own [evaluation pipeline](https://github.com/babylm-org/babylm-eval) at temperature 1. The baseline's scores are the BabyLM 2026 leaderboard's, as reported in [Looped GPT-BERT](https://arxiv.org/abs/2609.09691), Table 4. Its size is the one on its [Hugging Face page](https://huggingface.co/BabyLM-community/BabyLM-2026-Baseline-GPT2-Strict). CoBPE can't be exported to Hugging Face, so it's scored with `score_blimp.py`, which gives the same numbers as the pipeline (checked in #19).

| model | parameters | bits per byte (dev) | BLiMP | supplement | EWoK | entity tracking | COMPS |
|---|---|---|---|---|---|---|---|
| GPT-2 baseline | 98M | | 65.23 | 57.25 | 50.63 | 19.10 | 51.81 |
| bytes | 12.7M | 1.650 | **65.32** | **59.78** | 50.64 | **26.79** | 50.38 |
| BPE, 8k | 12.1M | **1.549** | 65.21 | 55.71 | **53.03** | 17.64 | **51.82** |
| CoBPE, 8k | 12.2M | 1.594 | 63.43 | 57.86 | | | |

EWoK, entity tracking and COMPS need the Hugging Face export, so CoBPE has no score for them. Entity tracking passages are often longer than the 256-token window. The models only see each passage's last 256 tokens (#21), while the baseline's window is 512.

Bits per byte is the loss on the whole dev set, in bits, divided by its bytes, so it compares any tokenizer fairly (#12). Lower is better. All three models saw the same 540M bytes of text in training.

### Which tokenizer

- **BPE predicts the text best.** At 1.549 bits per byte, it's 6% below bytes. Each of its tokens covers about 3 bytes, so a 256-token window holds about 800 bytes of text instead of 256.
- **The two split the downstream tasks.** Bytes do best on the supplement (4 points ahead of BPE) and entity tracking (9 points ahead, and 7.7 ahead of the baseline). BPE does best on EWoK (2.4 points ahead) and COMPS (1.4 points ahead, level with the baseline). BLiMP is a tie: 65.32 against 65.21 is within noise.
- **CoBPE uses 30% fewer positions than BPE but doesn't beat it here.** It lands between BPE and bytes on bits per byte (1.594), and about 2 points below both on BLiMP (63.43). On the supplement it's between them (57.86).

Each model was trained once, with one seed. So differences under about half a point on BLiMP shouldn't be read as real.

### int8

Scored on the first 500,000 dev predictions, so the bits per byte differ a little from the full dev set above.

| model | float32 | int8, one scale per row | bits per byte, float32 -> int8 | BLiMP (fast set), float32 -> int8 |
|---|---|---|---|---|
| bytes | 50.8 MB | 12.9 MB | 1.6206 -> 1.6207 | 65.50 -> 65.64 |
| BPE | 48.4 MB | 12.3 MB | 1.5021 -> 1.5022 | 65.66 -> 65.70 |
| CoBPE | 48.9 MB | 12.4 MB | 1.5326 -> 1.5327 | 63.75 -> 63.78 |

A quarter of the size for 0.0001 bits per byte. The BLiMP column uses BabyLM's fast set, 13,400 pairs.

### Speed

| | without | with | |
|---|---|---|---|
| KV cache, 8 × 1,000 tokens, M1 Pro GPU | 86 tokens/s | 821 tokens/s | 9.6× faster |
| KV cache, 1,000 tokens, 2-core CPU | 22 tokens/s | 166 tokens/s | 7.5× faster |
| batched serving, 8 clients, 2-core CPU | 112 tokens/s | 462 tokens/s | 4.1× the throughput |

`scripts/generation_speed.py` and `scripts/load_test.py` measure these on any machine.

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
| #10 | dropout, checkpoints, a 12.7M run on a laptop GPU | **1.144** (66.4% next-byte accuracy) in 10.3 hours |
| #11 | BLiMP scoring, the way BabyLM's pipeline does it | |
| #12 | byte-level BPE, tied embeddings, bits per byte | 3.09 bytes per token on dev |
| #13 | the CoBPE tokenizer ([Reif et al., COLM 2026](https://arxiv.org/abs/2610.05597)) | 29.9% fewer positions than BPE |
| #14 | the CoBPE model: modifier embeddings in, a gated modifier head out | |
| #16 | a KV cache | 7.5× faster writing |
| #17 | int8 weights with one scale per row | 3.95× smaller |
| #18 | an HTTP server with streaming and batching | 4.1× the throughput with 8 clients |
| #19 | export to Hugging Face GPT-2, and BabyLM's own pipeline | the same BLiMP numbers as our scorer |
| #20 | a web demo, and this README | |
| #21 | scoring inputs longer than the window, for entity tracking and COMPS | |

Losses up to #9 are nats per byte on the full dev set, from short runs on the CPU. Each PR's description goes through the idea step by step.

## Quick start

```bash
pip install -e ".[dev]"
pytest

# Data: the six *.train.txt files of BabyLM-community/BabyLM-2026-Strict-Small
# and the six *.dev files of BabyLM-community/BabyLM-dev, in one folder.
scripts/prepare_babylm.sh ~/Downloads/babylm

# Train. Each run saves to runs/<name>/ and can be resumed with --resume.
caffeinate -is scripts/train_12m.sh          # bytes, 12.7M, about 10 hours on an M1 Pro
caffeinate -is scripts/train_12m_bpe.sh      # BPE
caffeinate -is scripts/train_12m_cobpe.sh    # CoBPE

# Score, write, shrink.
PYTHONPATH=. python scripts/score_blimp.py --checkpoint runs/12m/best.pt --data ~/Downloads/babylm_eval/blimp_filtered
PYTHONPATH=. python scripts/sample.py --checkpoint runs/12m/best.pt --prompt "*MOT:	"
PYTHONPATH=. python scripts/quantize.py --checkpoint runs/12m/best.pt --val-data data/babylm_dev.txt --out runs/12m/int8.pt
```

## Try it in a browser

```bash
PYTHONPATH=. python scripts/serve.py --checkpoint runs/12m/best.pt
```

Then open http://localhost:8000. Type a prompt, and the text streams in as the model writes it. The same server answers `POST /generate` for programs:

```bash
curl -N localhost:8000/generate -d '{"prompt": "*MOT:\t", "max_tokens": 200, "temperature": 0.8}'
```

## BabyLM's own pipeline

```bash
pip install -e ".[hf]"
PYTHONPATH=. python scripts/export_hf.py --checkpoint runs/12m/best.pt --out hf/tinylm-12m
scripts/run_babylm_pipeline.sh hf/tinylm-12m ~/babylm-eval/strict
```

`export_hf.py` writes a plain `GPT2LMHeadModel` that loads with `AutoModelForCausalLM`, with no custom code. The pipeline script runs BLiMP, the supplement, EWoK, entity tracking and COMPS. Its data has to be downloaded first, as [babylm-eval](https://github.com/babylm-org/babylm-eval)'s README describes. CoBPE models can't be exported, since no Hugging Face model reads a base plus modifiers. They're scored with `score_blimp.py`.

## Layout

```
tinylm/
  tokenizer.py  bpe.py  cobpe.py         bytes, BPE, CoBPE
  attention.py  multi_head_attention.py  positions.py  feed_forward.py  layer_norm.py  block.py
  transformer.py  cobpe_model.py  modifiers.py   the models
  data.py  loss.py  training.py  checkpoint.py   training
  blimp.py                                       BLiMP scoring
  generate.py  kv_cache.py  cached_generate.py  batched_generate.py   writing text
  quantize.py  server.py  demo.html  hf_export.py   inference and serving
scripts/                                         everything you run
tests/                                           one test file per module
```

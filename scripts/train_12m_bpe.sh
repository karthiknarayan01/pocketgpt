#!/usr/bin/env bash
# Train the BPE version of the 12M model on BabyLM Strict-Small. Meant to be
# run by hand on a machine with a GPU.
#
#   scripts/train_12m_bpe.sh                                  start a new run
#   scripts/train_12m_bpe.sh --resume runs/12m_bpe/latest.pt  carry on after a stop
#
# Same width, heads, context, dropout and learning rate as train_12m.sh. The
# differences:
#
#   tokenizer   tokenizers/bpe_babylm_8k.json, 8,192 tokens, about 3.16 bytes each
#   embeddings  tied, so the 8,192 x 384 table is stored once (3.1M weights)
#   blocks      5 instead of 7, so the total stays close to the byte model:
#               12.1M parameters here vs 12.7M
#   steps       21,000 instead of 66,000. The data budget is the same 540M
#               bytes (about 100M words). At 3.16 bytes per token that's about
#               171M tokens, and 171M / (32 x 256) is about 21,000 steps.
#
# A 256-token window now holds about 800 bytes of text instead of 256.
#
# Logs and checkpoints go to runs/12m_bpe/. python -u keeps the log up to date.
set -euo pipefail

run_dir=runs/12m_bpe
mkdir -p "$run_dir"

PYTHONPATH=. python -u scripts/train.py \
    --model transformer \
    --tokenizer tokenizers/bpe_babylm_8k.json \
    --tie-embeddings \
    --data data/babylm_strict_small_train.txt \
    --val-data data/babylm_dev.txt \
    --embedding-dim 384 \
    --num-layers 5 \
    --num-heads 6 \
    --context-length 256 \
    --batch-size 32 \
    --dropout 0.1 \
    --lr 1e-3 \
    --warmup-steps 1000 \
    --steps 21000 \
    --eval-interval 1000 \
    --eval-batches 20 \
    --checkpoint-dir "$run_dir" \
    "$@" 2>&1 | tee -a "$run_dir/train.log"

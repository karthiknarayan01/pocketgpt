#!/usr/bin/env bash
# Train the CoBPE version of the 12M model on BabyLM Strict-Small. Meant to
# be run by hand on a machine with a GPU.
#
#   scripts/train_12m_cobpe.sh                                    start a new run
#   scripts/train_12m_cobpe.sh --resume runs/12m_cobpe/latest.pt  carry on after a stop
#
# The same model as train_12m_bpe.sh: 5 blocks, C = 384, 6 heads, tied
# embeddings, 8,192 base tokens. The modifier layers add about 116K
# parameters, so the total is 12.2M against BPE's 12.1M.
#
# The data budget is the same 540M bytes (about 100M words). A CoBPE
# position covers about 4.44 bytes, so that's about 122M positions, or
# 15,000 steps of 32 x 256 positions. Each window holds about 1,130 bytes
# of text, against about 800 for BPE.
#
# Logs and checkpoints go to runs/12m_cobpe/. python -u keeps the log up to date.
set -euo pipefail

run_dir=runs/12m_cobpe
mkdir -p "$run_dir"

PYTHONPATH=. python -u scripts/train.py \
    --model transformer \
    --tokenizer tokenizers/cobpe_babylm_8k.json \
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
    --steps 15000 \
    --eval-interval 1000 \
    --eval-batches 20 \
    --checkpoint-dir "$run_dir" \
    "$@" 2>&1 | tee -a "$run_dir/train.log"

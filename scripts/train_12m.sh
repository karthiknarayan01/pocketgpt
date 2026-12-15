#!/usr/bin/env bash
# Train the 12.7M-parameter model on BabyLM Strict-Small. Meant to be run by
# hand on a machine with a GPU. It takes hours.
#
#   scripts/train_12m.sh                          start a new run
#   scripts/train_12m.sh --resume runs/12m/latest.pt     carry on after a stop
#
# The model: C = 384, 7 blocks, 6 heads of size 64, a 256-byte context, and
# dropout 0.1. About 12.7M parameters.
#
# The length: 66,000 steps x 32 windows x 256 bytes is about 540M bytes. The
# training set is 54M bytes, so that's 10 passes over it, which is about
# 100M words. That's the most a Strict-Small model may see, counting
# repeats.
#
# Everything the run prints also goes to runs/12m/train.log. Checkpoints go
# to runs/12m/latest.pt and runs/12m/best.pt.
#
# python -u turns off output buffering. Without it, Python holds back
# printed lines when its output goes into a pipe (here, into tee), and they
# only reach the log much later.
set -euo pipefail

run_dir=runs/12m
mkdir -p "$run_dir"

PYTHONPATH=. python -u scripts/train.py \
    --model transformer \
    --data data/babylm_strict_small_train.txt \
    --val-data data/babylm_dev.txt \
    --embedding-dim 384 \
    --num-layers 7 \
    --num-heads 6 \
    --context-length 256 \
    --batch-size 32 \
    --dropout 0.1 \
    --lr 1e-3 \
    --warmup-steps 1000 \
    --steps 66000 \
    --eval-interval 1000 \
    --eval-batches 20 \
    --checkpoint-dir "$run_dir" \
    "$@" 2>&1 | tee -a "$run_dir/train.log"

#!/usr/bin/env bash
# Combine the BabyLM Strict-Small files into one training file and one dev file.
#
#   scripts/prepare_babylm.sh ~/Downloads/babylm
#
# The folder should hold the six *.train.txt files from
# BabyLM-community/BabyLM-2026-Strict-Small and the six *.dev files from
# BabyLM-community/BabyLM-dev. The results go to data/, which git ignores.
set -euo pipefail

source_dir="${1:?usage: scripts/prepare_babylm.sh <folder with the BabyLM files>}"
mkdir -p data
cat "$source_dir"/*.train.txt > data/babylm_strict_small_train.txt
cat "$source_dir"/*.dev > data/babylm_dev.txt
wc -cw data/babylm_strict_small_train.txt data/babylm_dev.txt

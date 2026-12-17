#!/usr/bin/env bash
# Score an exported model with BabyLM's own evaluation pipeline: the
# zero-shot tasks of the Strict-Small track.
#
#   scripts/run_babylm_pipeline.sh hf/pocketgpt-12m ~/babylm-eval/strict
#   scripts/run_babylm_pipeline.sh hf/pocketgpt-12m ~/babylm-eval/strict evaluation_data/fast_eval
#   scripts/run_babylm_pipeline.sh hf/pocketgpt-12m ~/babylm-eval/strict evaluation_data/full_eval entity_tracking comps
#
# Arguments:
#   1. a folder written by scripts/export_hf.py
#   2. the "strict" folder of https://github.com/babylm-org/babylm-eval,
#      with its requirements installed and its data downloaded (see its
#      README: python -m scripts.download_evals, then the EWoK step)
#   3. optional: the data folder inside it, evaluation_data/full_eval by default
#   4. optional: which tasks to run, out of blimp supplement ewok entity_tracking
#      comps. All five by default.
#
# Results go to results/<model name>/main/zero_shot/causal/ inside the
# pipeline folder, one best_temperature_report.txt per task.
set -euo pipefail

model_dir=$(cd "$1" && pwd)
pipeline_dir=$2
eval_dir=${3:-evaluation_data/full_eval}
shift $(( $# < 3 ? $# : 3 ))
tasks=${*:-blimp supplement ewok entity_tracking comps}

cd "$pipeline_dir"
run() {
    python -m evaluation_pipeline.sentence_zero_shot.run \
        --model_path_or_name "$model_dir" --backend causal --save_predictions "$@"
}
for task in $tasks; do
    case $task in
        blimp) run --task blimp --data_path "$eval_dir/blimp_filtered" ;;
        supplement) run --task blimp --data_path "$eval_dir/supplement_filtered" ;;
        ewok) run --task ewok --data_path "$eval_dir/ewok_filtered" ;;
        entity_tracking) run --task entity_tracking --data_path "$eval_dir/entity_tracking" ;;
        comps) run --task comps --data_path "$eval_dir/comps" ;;
        *) echo "unknown task $task" >&2; exit 1 ;;
    esac
done

name=$(basename "$model_dir")
for report in results/"$name"/main/zero_shot/causal/*/*/best_temperature_report.txt; do
    echo "$(dirname "$report" | sed 's|.*/causal/||'): $(grep -A1 'AVERAGE ACCURACY' "$report" | tail -1)"
done

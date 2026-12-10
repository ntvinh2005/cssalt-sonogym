#!/usr/bin/env bash
#SBATCH --job-name=sg-v153-study
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:30:00
set -euo pipefail
runtime="${1:?}"
root="${2:?}"
out="${3:?}"
phase="${4:-study}"
folds=(fold-0 fold-1 fold-2 fold-3)
historical=(calibration retrospective)
mkdir -p "$out/logs"
run() {
    bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m workflows.multi_anatomy.stage1_landmark_v153_evaluate "$root" "$out" "$@"
}
batch() {
    local action="$1" mode="$2" stage status=0 pid
    shift 2
    local -a pids=()
    for stage in "$@"; do
        run "$action" --stage "$stage" --mode "$mode" >"$out/logs/v153-$action-$mode-$stage.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    return "$status"
}
if [[ "$phase" == study ]]; then
    run freeze
    batch diagnose ideal "${folds[@]}"
    batch diagnose ideal "${historical[@]}"
    bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" experiments/multi_anatomy/stage1_model_b_v15_3/review.py "$out" diagnostics
    run detector-replay
    for group in development historical; do
        if [[ "$group" == development ]]; then stages=("${folds[@]}")
        else stages=("${historical[@]}"); fi
        batch actor ideal "${stages[@]}"
        batch evaluate ideal "${stages[@]}"
        if [[ "$group" == development ]]; then run development; fi
    done
elif [[ "$phase" == followup ]]; then
    eligible() {
        python3 -c 'import json, sys; raise SystemExit(not json.load(open(sys.argv[1]))[sys.argv[2]])' "$out/development.json" "$1"
    }
    if eligible eligible; then
        batch actor detector fold-1
        batch evaluate detector fold-1
    fi
    if eligible sensitivity_arms; then
        for step in sensitivity-actor sensitivity-evaluate; do
            batch "$step" ideal "${folds[@]}"
            batch "$step" ideal "${historical[@]}"
        done
    fi
else
    exit 2
fi

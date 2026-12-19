#!/usr/bin/env bash
set -euo pipefail
dir=experiments/multi_anatomy/stage1_model_a_v4
runtime="${1:?}"
root="${2:?}"
out="${3:?}"
capture="${4:?}"
[[ "$capture" =~ ^[0-9]+$ ]]
ledger="$out/jobs.tsv"
exec 9>"$out/submit-v4.lock"
flock -n 9
base=(--parsable --account=anest-dept --qos=anest-dept --cpus-per-task=2 --mem=20G --kill-on-invalid-dep=yes)
gpu=(--partition=hpg-turin --gres=gpu:l4:1)
cpu=(--partition=hpg-default)
submit() {
    local label="$1" ids
    shift
    ids=$(awk -v stage="$label" '$1 == stage {print $2}' "$ledger")
    if [[ -z "$ids" ]]; then
        ids=$(sbatch "${base[@]}" --job-name="sg-a2v4-$label" --output="$out/logs/$label-%A_%a.log" "$@")
        [[ "$ids" =~ ^[0-9]+$ ]]
        printf '%s\t%s\n' "$label" "$ids" >> "$ledger"
    fi
    printf '%s\n' "$ids"
}
cohort=$(submit lock "${cpu[@]}" --time=00:20:00 --dependency="afterany:$capture" \
    "$dir/runtime.sbatch" "$runtime" dataset "$root" "$out" "$runtime" lock)
bank=$(submit fitting-render "${gpu[@]}" --time=00:35:00 --array=0-55%2 --dependency="afterok:$cohort" \
    "$dir/runtime.sbatch" "$runtime" dataset "$root" "$out" "$runtime" fit)
integrity=$(submit fitting-integrity "${cpu[@]}" --time=00:40:00 --dependency="afterok:$bank" \
    "$dir/runtime.sbatch" "$runtime" dataset "$root" "$out" "$runtime" fit-integrity)
train=$(submit matched-train "${gpu[@]}" --time=01:00:00 --array=0-3%2 --dependency="afterok:$integrity" \
    "$dir/train.sbatch" "$runtime" "$out")
held=$(submit held-render "${gpu[@]}" --time=00:35:00 --array=0-23%2 --dependency="afterok:$train" \
    "$dir/runtime.sbatch" "$runtime" dataset "$root" "$out" "$runtime" held)
held_ok=$(submit held-integrity "${cpu[@]}" --time=00:30:00 --dependency="afterok:$held" \
    "$dir/runtime.sbatch" "$runtime" dataset "$root" "$out" "$runtime" held-integrity)
printf '%s\n' "$cohort $bank $integrity $train $held $held_ok"

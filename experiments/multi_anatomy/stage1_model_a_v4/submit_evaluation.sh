#!/usr/bin/env bash
set -euo pipefail
runtime="${1:?}"
root="${2:?}"
prior="${3:?}"
out="${4:?}"
oldcode="${5:?}"
external="${6:?}"
data="${7:?}"
dir=experiments/multi_anatomy/stage1_model_a_v4
ledger="$out/jobs.tsv"
exec 9>"$out/submit-v4.lock"
flock -n 9
base=(--parsable --account=anest-dept --qos=anest-dept --cpus-per-task=2 --mem=20G --kill-on-invalid-dep=yes)
gpu=(--partition=hpg-turin --gres=gpu:l4:1)
cpu=(--partition=hpg-default)
submit() {
    local label="$1" id
    shift
    id=$(awk -v stage="$label" '$1 == stage {print $2}' "$ledger")
    if [[ -z "$id" ]]; then
        id=$(sbatch "${base[@]}" --job-name="sg-a2v4-$label" --output="$out/logs/$label-%A_%a.log" "$@")
        [[ "$id" =~ ^[0-9]+$ ]]
        printf '%s\t%s\n' "$label" "$id" >> "$ledger"
    fi
    printf '%s\n' "$id"
}
held=$(awk '$1=="held-integrity"{print $2}' "$ledger")
[[ "$held" =~ ^[0-9]+$ ]]
historical=$(submit historical-score "${gpu[@]}" --time=00:40:00 --array=0-4%2 --dependency="afterok:$held" \
    "$dir/score.sbatch" "$runtime" "$root" "$prior" "$out" historical)
select=$(submit select "${cpu[@]}" --time=00:15:00 --dependency="afterok:$historical" \
    "$dir/runtime.sbatch" "$runtime" score "$root" "$prior" "$out" select)
full=$(submit full-train "${gpu[@]}" --time=01:30:00 --dependency="afterok:$select" \
    "$dir/train.sbatch" "$runtime" "$out" SELECTED --full)
test=$(submit postselection-score "${gpu[@]}" --time=00:50:00 --array=0-6%2 --dependency="afterok:$full" \
    "$dir/score.sbatch" "$runtime" "$root" "$prior" "$out" postselection)
real=$(submit cavalcanti "${gpu[@]}" --time=01:30:00 --array=0-1%2 --dependency="afterok:$test" \
    "$dir/score.sbatch" "$runtime" "$root" "$prior" "$out" real "$oldcode" "$external" "$data")
report=$(submit report "${cpu[@]}" --time=00:25:00 --dependency="afterok:$real" \
    "$dir/runtime.sbatch" "$runtime" results "$out" "$external" "$oldcode")
printf '%s\n' "$historical $select $full $test $real $report"

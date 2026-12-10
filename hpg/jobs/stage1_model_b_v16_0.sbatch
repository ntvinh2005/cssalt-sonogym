#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=3
#SBATCH --mem=12G
#SBATCH --time=00:20:00
#SBATCH --job-name=sg-v160
set -euo pipefail
runtime="$1"
root="$2"
out="$3"
run() {
    bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
        -m workflows.multi_anatomy.stage1_landmark_v160 "$root" "$out" "$@"
}
stages() {
    local action="$1" status=0 pid
    shift
    local pids=()
    for stage in "$@"; do
        run "$action" --stage "$stage" &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do
        wait "$pid" || status=1
    done
    return "$status"
}
run protocol
stages oracle fold-0 fold-1 fold-2
stages oracle fold-3
run gate
stages oracle calibration retrospective
run replay

#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=01:00:00
#SBATCH --job-name=sg-v161
set -euo pipefail
runtime="$1"
root="$2"
out="$3"
action="$4"
run() {
    bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
        -m workflows.multi_anatomy.stage1_landmark_v161 "$root" "$out" "$@"
}
stages() {
    local pid status=0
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
if [[ "$action" == graph || "$action" == geometry ]]; then
    stages fold-0 fold-1 fold-2 fold-3
    stages calibration retrospective
    if [[ "$action" == graph ]]; then run replay; fi
fi
if [[ "$action" == study ]]; then
    action=geometry
    stages fold-0 fold-1 fold-2 fold-3
    stages calibration retrospective
    action=matched
fi
if [[ "$action" == matched ]]; then
    stages fold-0 fold-1 fold-2 fold-3
    stages calibration retrospective
    bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
        experiments/multi_anatomy/stage1_model_b_v16_1/review.py "$root" "$out" review
fi

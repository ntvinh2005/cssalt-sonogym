#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=18G
#SBATCH --time=01:00:00
#SBATCH --job-name=sg-v163
set -euo pipefail
runtime="$1"
root="$2"
out="$3"
phase="$4"
run() {
    bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m workflows.multi_anatomy.stage1_landmark_v163 "$root" "$out" "$@"
}
wave() {
    local task="$1" status=0 pid
    shift
    local pids=()
    for stage in "$@"; do
        run "$task" --stage "$stage" &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    return "$status"
}
if [[ "$phase" == reproduce ]]; then
    run protocol
    wave replay fold-0 fold-1 fold-2 fold-3
    wave replay calibration retrospective
    run lock-replay
elif [[ "$phase" == study ]]; then
    wave fitting fold-0 fold-1 fold-2 fold-3
    run lock-fitting
    wave predict fold-0 fold-1 fold-2 fold-3
    run seal-development
fi
if [[ "$phase" == study || "$phase" == score ]]; then
    wave evaluate fold-0 fold-1 fold-2 fold-3
    run decide
    wave predict calibration retrospective
    run seal-historical
    wave evaluate calibration retrospective
elif [[ "$phase" != reproduce ]]; then
    exit 2
fi

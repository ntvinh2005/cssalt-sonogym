#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=18G
#SBATCH --time=00:30:00
#SBATCH --job-name=sg-v162
set -euo pipefail
runtime="$1"
root="$2"
out="$3"
phase="$4"
run() {
    bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m "$1" "$root" "$out" "${@:2}"
}
wave() {
    local module="$1" task="$2" status=0 pid
    shift 2
    local pids=()
    for stage in "$@"; do
        if [[ "$task" == - ]]; then
            run "$module" "$stage" &
        else
            run "$module" "$task" --stage "$stage" &
        fi
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    return "$status"
}
name=workflows.multi_anatomy.stage1_landmark_v162
if [[ "$phase" == reproduce ]]; then
    wave "${name}_reproduce" - fold-0 fold-1 fold-2 fold-3
    wave "${name}_reproduce" - calibration retrospective
    run "${name}_reproduce" lock
elif [[ "$phase" == study ]]; then
    run "$name" protocol
    wave "$name" predict fold-0 fold-1 fold-2 fold-3
    run "$name" seal-development
    wave "$name" evaluate fold-0 fold-1 fold-2 fold-3
    run "$name" decide
    wave "$name" predict calibration retrospective
    run "$name" seal-historical
    wave "$name" evaluate calibration retrospective
else
    exit 2
fi

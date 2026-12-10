#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:20:00
#SBATCH --job-name=sg-v155-study
set -euo pipefail
runtime="$1"
root="$2"
out="$3"
run() {
    bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
        -m workflows.multi_anatomy.stage1_transition_v155 "$root" "$out" "$@"
}
parallel_stages() {
    local action="$1"
    shift
    local pids=() status=0
    for stage in "$@"; do
        run "$action" --stage "$stage" &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do
        wait "$pid" || status=1
    done
    return "$status"
}
if [[ "${4:-}" == merge ]]; then
    parallel_stages merge fold-0 fold-1 fold-2 fold-3
    parallel_stages merge calibration retrospective
    exit
fi
run protocol
parallel_stages scores fold-0 fold-1 fold-2 fold-3
parallel_stages scores calibration retrospective
parallel_stages evaluate fold-0 fold-1 fold-2 fold-3
run decision
parallel_stages evaluate calibration retrospective
run replay

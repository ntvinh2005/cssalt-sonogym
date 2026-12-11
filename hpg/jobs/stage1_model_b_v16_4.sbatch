#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=00:20:00
#SBATCH --job-name=sg-v164
set -euo pipefail
runtime="$1"
root="$2"
out="$3"
phase="${4:-all}"
run() {
    bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m workflows.multi_anatomy.stage1_landmark_v164 "$root" "$out" "$@"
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
d28=(fold-0 fold-1 fold-2 fold-3)
history=(calibration retrospective)
if [[ "$phase" == all || "$phase" == oracle ]]; then
    run protocol
    wave inventory "${d28[@]}"
    run lock-inventory
    wave oracle "${d28[@]}"
    run gate
fi
if [[ "$phase" == all || "$phase" == score ]]; then
    if grep -q '"go": true' "$out/oracle_gate.json"; then
        wave predict "${d28[@]}"
        run lock-actor
        wave evaluate "${d28[@]}"
    fi
    run decide
    wave inventory "${history[@]}"
    run lock-inventory --historical
    if grep -q '"go": true' "$out/oracle_gate.json"; then
        wave predict "${history[@]}"
        run lock-actor --historical
    fi
    wave oracle "${history[@]}"
    run historical-oracle --historical
    if grep -q '"go": true' "$out/oracle_gate.json"; then
        wave evaluate "${history[@]}"
    fi
fi

#!/bin/bash
set -euo pipefail
runtime=$1
root=$2
out=$3
run=(bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m workflows.multi_anatomy.stage1_landmark_v141)
folds() {
    local pass=$1
    local pids=() fail=0
    for i in {0..3}; do
        "${run[@]}" evaluate "$root" "$out" --fold "$i" > "$out/$pass-$i.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
    (( fail == 0 ))
}
if [[ ! -f "$out/development.sha256" ]]; then
    if [[ ! -f "$out/combined.sha256" ]]; then
        folds D28
        "${run[@]}" select "$root" "$out"
    fi
    if [[ -f "$out/combined.sha256" ]]; then
        folds combined
        "${run[@]}" select "$root" "$out"
    fi
fi
"${run[@]}" evaluate "$root" "$out" --role calibration > "$out/calibration.log" 2>&1 &
p1=$!
"${run[@]}" evaluate "$root" "$out" --role retrospective > "$out/retrospective.log" 2>&1 &
p2=$!
wait "$p1"
wait "$p2"

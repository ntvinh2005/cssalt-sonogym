#!/bin/bash
set -euo pipefail
runtime=$1
root=$2
out=$3
run=(bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime")
entry=workflows.multi_anatomy.stage1_landmark_v141
summary=experiments.multi_anatomy.stage1_model_b_v14_1.caudal
folds() {
    local policy=$1
    local pids=() fail=0
    for i in {0..3}; do
        "${run[@]}" -m "$entry" evaluate "$root" "$out" --fold "$i" --anchor-policy "$policy" > "$out/$policy-$i.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
    (( fail == 0 ))
}
if [[ ! -f "$out/caudal/selection.sha256" ]]; then
    if [[ ! -f "$out/caudal/combined.sha256" ]]; then
        folds P1
        "${run[@]}" -m "$summary" lock "$root" "$out"
    fi
    if [[ -f "$out/caudal/combined.sha256" ]]; then
        folds P2
        "${run[@]}" -m "$summary" lock "$root" "$out"
    fi
fi
for role in calibration retrospective; do
    "${run[@]}" -m "$entry" evaluate "$root" "$out" --role "$role" --anchor-policy P1 > "$out/P1-$role.log" 2>&1 &
    p1=$!
    if [[ -f "$out/caudal/combined.sha256" ]]; then
        "${run[@]}" -m "$entry" evaluate "$root" "$out" --role "$role" --anchor-policy P2 > "$out/P2-$role.log" 2>&1 &
        p2=$!
        wait "$p2"
    fi
    wait "$p1"
done

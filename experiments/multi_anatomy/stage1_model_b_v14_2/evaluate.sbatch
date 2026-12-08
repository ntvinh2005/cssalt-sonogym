#!/bin/bash
set -euo pipefail
runtime=$1
root=$2
out=$3
run=(bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m workflows.multi_anatomy.stage1_landmark_v142)
if [[ ! -f "$out/development.sha256" ]]; then
    pids=()
    for i in {0..3}; do
        "${run[@]}" evaluate "$root" "$out" --fold "$i" > "$out/D28-$i.log" 2>&1 &
        pids+=("$!")
    done
    fail=0
    for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
    (( fail == 0 ))
    "${run[@]}" select "$root" "$out"
fi
for role in calibration retrospective; do
    "${run[@]}" evaluate "$root" "$out" --role "$role" > "$out/$role.log" 2>&1
done

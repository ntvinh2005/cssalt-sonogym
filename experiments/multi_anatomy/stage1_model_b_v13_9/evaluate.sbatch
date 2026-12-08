#!/usr/bin/env bash
set -euo pipefail
run=(bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "${1:?}")
root="${2:?}"
out="${3:?}"
entry=workflows.multi_anatomy.stage1_landmark_v139_run
run_four() {
    local tag="$1"
    shift
    local children=() index worker failed=0
    for index in {0..3}; do
        "${run[@]}" -m "$entry" "$@" --index "$index" > "$out/$tag-$index.log" 2>&1 &
        children+=("$!")
    done
    for worker in "${children[@]}"; do
        wait "$worker" || failed=1
    done
    (( failed == 0 ))
}
run_four predict-D28 predict "$root" "$out"
run_four number-D28 fold "$root" "$out"
"${run[@]}" -m "$entry" select "$root" "$out"
run_four predict-calibration predict "$root" "$out" --role calibration
run_four predict-retrospective predict "$root" "$out" --role retrospective
run_four number-historical historical "$root" "$out"
"${run[@]}" -m experiments.multi_anatomy.stage1_model_b_v13_9.review "$root" "$out"

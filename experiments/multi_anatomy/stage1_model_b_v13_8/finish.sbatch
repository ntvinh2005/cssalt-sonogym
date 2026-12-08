#!/usr/bin/env bash
set -euo pipefail
run=(bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "${1:?}")
root="${2:?}"
out="${3:?}"
entry=workflows.multi_anatomy.stage1_landmark_v138_run
"${run[@]}" -m "$entry" decision "$root" "$out"
if python3 - "$out/transfer_decision.json" <<'PY'
import json, sys
with open(sys.argv[1]) as stream:
    allowed = json.load(stream)["refit"]
raise SystemExit(0 if allowed else 1)
PY
then
    children=()
    for i in {0..3}; do
        "${run[@]}" -m "$entry" fold "$root" "$out" --index "$i" --method S2 > "$out/refit-$i.log" 2>&1 &
        children+=("$!")
    done
    failed=0
    for child in "${children[@]}"; do
        wait "$child" || failed=1
    done
    (( failed == 0 )) || exit 1
fi
"${run[@]}" -m "$entry" historical "$root" "$out"
"${run[@]}" -m experiments.multi_anatomy.stage1_model_b_v13_8.review "$root" "$out"

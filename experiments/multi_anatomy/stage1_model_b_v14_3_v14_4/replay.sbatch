#!/bin/bash
set -euo pipefail
runtime=$1
root=$2
out=$3
run=(bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m workflows.multi_anatomy.stage1_landmark_v144)
if [[ ! -f "$out/replay_inventory.sha256" ]]; then
    "${run[@]}" inventory "$root" "$out"
fi
pids=()
for item in D28:s1123 D28:s1391 D28:s0703 retrospective:s1233 retrospective:s1372; do
    role=${item%:*}
    sid=${item#*:}
    if ! python3 -c 'import json,sys; a=json.load(open(sys.argv[1]))[sys.argv[2]]["files"]; sys.exit(0 if all(a.values()) else 1)' "$out/replay_inventory.json" "$sid"; then
        printf 'Missing archived acquisition components for %s\n' "$sid"
        continue
    fi
    if [[ -f "$out/replay/$sid/evaluation.sha256" ]]; then continue; fi
    "${run[@]}" replay "$root" "$out" --role "$role" --anatomy "$sid" > "$out/replay-$sid.log" 2>&1 &
    pids+=("$!")
    if (( ${#pids[@]} == 3 )); then
        for pid in "${pids[@]}"; do wait "$pid"; done
        pids=()
    fi
done
for pid in "${pids[@]}"; do wait "$pid"; done

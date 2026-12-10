#!/usr/bin/env bash
#SBATCH --job-name=sg-v152-prep
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=00:20:00
set -euo pipefail
runtime="${1:?}"
root="${2:?}"
out="${3:?}"
stage="${4:?}"
mkdir -p "$out/logs"
run() {
    bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m workflows.multi_anatomy.stage1_transition_v152_data \
        "$root" "$out" "$@"
}
if [[ "$stage" == fit ]]; then
    run split
    group=fold_fit
else
    group=held
fi
mapfile -t cases < <(python3 -c 'import json, sys; print(*json.load(open(sys.argv[1]))[sys.argv[2]], sep="\n")' "$out/split.json" "$group")
status=0
pids=()
for sid in "${cases[@]}"; do
    run "$stage" "$sid" >"$out/logs/$stage-$sid.log" 2>&1 &
    pids+=("$!")
    if ((${#pids[@]} == 4)); then
        for pid in "${pids[@]}"; do wait "$pid" || status=1; done
        pids=()
    fi
done
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"

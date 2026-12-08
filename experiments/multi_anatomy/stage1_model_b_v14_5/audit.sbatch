#!/usr/bin/env bash
#SBATCH --job-name=sg-v145-audit
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=00:10:00
set -euo pipefail
runtime="${1:?}"
root="${2:?}"
out="${3:?}"
shift 3
cases=( "$@" )
if ((${#cases[@]} == 0)); then
    cases=(D28:s0703 D28:s1123 D28:s1391 D28:s1267 D28:s1373 retrospective:s1372 retrospective:s1233)
fi
mkdir -p "$out/logs"

status=0
pids=()
for key in "${cases[@]}"; do
    role="${key%:*}"
    id="${key#*:}"
    bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m workflows.multi_anatomy.stage1_landmark_v145 \
        "$root" "$out" "$role" "$id" >"$out/logs/$id.log" 2>&1 &
    pids+=("$!")
    if ((${#pids[@]} == 4)); then
        for pid in "${pids[@]}"; do wait "$pid" || status=1; done
        pids=()
    fi
done
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"

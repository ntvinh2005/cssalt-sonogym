#!/usr/bin/env bash
#SBATCH --job-name=sg-v150-views
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=00:25:00
set -euo pipefail
runtime="${1:?}"
root="${2:?}"
out="${3:?}"
mkdir -p "$out/logs"
pids=()
for shard in "${@:4}"; do
    bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m workflows.multi_anatomy.stage1_landmark_v150 \
        "$root" "$out" "$shard" 4 >"$out/logs/inventory-$shard.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"

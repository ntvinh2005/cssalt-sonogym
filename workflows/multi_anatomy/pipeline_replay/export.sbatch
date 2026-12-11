#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH --job-name=sg-replay-44
set -euo pipefail
repo="$1"
runtime="$2"
root="$3"
out="$4"
cd "$repo"
pids=()
for i in 0 1 2 3; do
    bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" "$repo/workflows/multi_anatomy/pipeline_replay/export.py" "$root" "$out" export --shard "$i" --shards 4 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"

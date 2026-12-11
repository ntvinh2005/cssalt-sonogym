#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH --job-name=sg-replay-usd
set -euo pipefail
runtime="$1"
out="$2"
source_dir="$(dirname "$(realpath "$0")")"
site="$runtime/envs/sonogym/lib/python3.10/site-packages/isaacsim/extscache"
usd=$(find "$site" -maxdepth 1 -type d -name 'omni.usd.libs-*' -print -quit)
export PYTHONPATH="$usd:$source_dir" LD_LIBRARY_PATH="$usd/bin:$usd/lib" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PXR_WORK_THREAD_LIMIT=1
python="$runtime/envs/sonogym/bin/python"
pids=()
for i in 0 1 2 3; do
    "$python" "$source_dir/export_usd.py" "$out/viewer" --shard "$i" --shards 4 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
(( status == 0 ))
"$python" -c 'from pathlib import Path; from export_usd import index; import sys; index(Path(sys.argv[1]))' "$out/viewer/isaac-sim"

#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-dev
#SBATCH --cpus-per-task=3
#SBATCH --mem=24G
#SBATCH --time=00:55:00
#SBATCH --job-name=sg-ma-v3-pipe
set -euo pipefail
runtime="$1"
root="$2"
out="$3"
stage="$4"
pids=()
for ((i=0;i<SLURM_CPUS_PER_TASK;i++)); do
  bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -c '
import importlib
import sys
from pathlib import Path
name={"actor":"stage1_model_a_v2_actor","evaluate":"stage1_model_a_v3_eval"}[sys.argv[1]]
mod=importlib.import_module("workflows.multi_anatomy."+name)
mod.run(Path(sys.argv[2]),Path(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]))
' "$stage" "$root" "$out" "$i" "$SLURM_CPUS_PER_TASK" > "$out/$stage-$SLURM_JOB_ID-shard-$i.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"

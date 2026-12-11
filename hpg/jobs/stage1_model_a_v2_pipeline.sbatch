#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-dev
#SBATCH --cpus-per-task=3
#SBATCH --mem=24G
#SBATCH --time=00:50:00
#SBATCH --job-name=sg-ma2-pipe
set -euo pipefail
rt="$1"; root="$2"; out="$3"
module="$4"
pids=()
for ((i=0;i<SLURM_CPUS_PER_TASK;i++)); do
  bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$rt" -c \
  'import importlib,sys; from pathlib import Path; importlib.import_module("workflows.multi_anatomy.stage1_model_a_v2_"+sys.argv[1]).run(Path(sys.argv[2]),Path(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]))' \
  "$module" "$root" "$out" "$i" "$SLURM_CPUS_PER_TASK" > "$out/$module-$SLURM_JOB_ID-shard-$i.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"

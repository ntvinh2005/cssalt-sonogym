#!/usr/bin/env bash
#SBATCH --job-name=sg-v41-external
#SBATCH --account=anest-dept
#SBATCH --cpus-per-task=2
#SBATCH --mem=20G
#SBATCH --time=01:15:00
#SBATCH --output=artifacts/stage1-v41/external_segmentation/job-%j.log
set -euo pipefail
base=experiments/multi_anatomy/stage1_v41/external_segmentation
out=artifacts/stage1-v41/external_segmentation
sha256sum "$base"/{run.py,source.py,bcdu.py,env.sh} > "$out/source-$SLURM_JOB_ID.sha256"
if [[ "$1" == "prepare" ]]; then
  bash "$base/env.sh" check
fi
if [[ "$1" == "full" ]]; then
  shift
  bash "$base/env.sh" sim
  bash "$base/env.sh" fit "$@"
else
  bash "$base/env.sh" "$@"
fi

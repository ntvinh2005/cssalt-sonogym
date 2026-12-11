#!/bin/bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=20G
#SBATCH --time=03:00:00
#SBATCH --job-name=sg-b-v17
set -euo pipefail
runtime="$1"
root="$2"
out="$3"
shift 3
for stage in "$@"; do
  bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m workflows.multi_anatomy.stage1_landmark_v17 run "$root" "$out" "$stage"
done

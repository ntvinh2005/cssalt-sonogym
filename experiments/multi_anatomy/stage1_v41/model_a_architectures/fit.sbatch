#!/usr/bin/env bash
#SBATCH --job-name=sg-v41-a2-architecture
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --gres=gpu:l4:1
#SBATCH --time=01:30:00
#SBATCH --output=artifacts/stage1-v41/model_a_architectures/fit-%j.log
set -euo pipefail
a=experiments/multi_anatomy/stage1_v41/model_a_architectures
d=experiments/multi_anatomy/stage1_v41/data_efficiency
sha256sum "$a"/{detector_architectures.py,fit.sbatch} "$d"/{engine.py,runtime.sh,architectures.py}
bash "$d/runtime.sh" architectures --job "$SLURM_JOB_ID"

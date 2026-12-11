#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --job-name=sg-ma-v3-final
set -euo pipefail
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$1" -m workflows.multi_anatomy.stage1_model_a_v3_final "$2" "$3"

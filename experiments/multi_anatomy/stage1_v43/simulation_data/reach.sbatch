#!/bin/bash
#SBATCH --job-name=sg-v43-candidate-audit
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=2
#SBATCH --gpus=l4:1
#SBATCH --mem=12G
#SBATCH --time=00:25:00
#SBATCH --output=artifacts/stage1-v43/simulation_data/reach-%j.log

source experiments/multi_anatomy/stage1_v43/simulation_data/environment.sh
"$python" -m "$sim_package.reach" "${sim_args[@]}"

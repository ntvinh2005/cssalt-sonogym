#!/bin/bash
#SBATCH --job-name=sg-v43-sim-labels
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-dev,hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:50:00
#SBATCH --output=artifacts/stage1-v43/simulation_data/prepare-%j.log

source experiments/multi_anatomy/stage1_v43/simulation_data/environment.sh
"$python" -m "$sim_package.prepare" "${sim_args[@]}"

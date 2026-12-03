#!/usr/bin/env bash
#SBATCH --job-name=sg_expansion_capture
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:l4:1
#SBATCH --mem=12G
#SBATCH --time=00:29:00
set -euo pipefail
study="$1"
cutoff="$2"
shift 2
cases=("$@")
case="${cases[${SLURM_ARRAY_TASK_ID:?}]}"
[[ -f "$study/$case/plan.json" ]]
exec bash hpg/jobs/multi_anatomy_acquisition_recovery.sbatch "$study" "$case" "$cutoff"

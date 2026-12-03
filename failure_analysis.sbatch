#!/usr/bin/env bash
#SBATCH --job-name=sg_failure_analysis
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-default
#SBATCH --qos=anest-dept
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:18:00
set -euo pipefail
runtime="${1:?SonoGym runtime}"
module="${2:?analysis module}"
shift 2
export PYTHONPATH="$PWD/source/spinal_surgery:$PWD/source/spinal_surgery/spinal_surgery/evaluation:$PWD/workflows/two_stage_navigation:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/sonogym-mpl-${SLURM_JOB_ID:-local}"
"$runtime/envs/sonogym/bin/python" -m "workflows.multi_anatomy.$module" "$@"

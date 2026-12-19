#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
set -euo pipefail
runtime="${1:?}"
root="${2:?}"
out="${3:?}"
mode="${4:?}"
shift 4
case_dir="$PWD/experiments/multi_anatomy/stage1_model_a_domain_randomization"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$runtime/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
export MPLBACKEND=Agg MPLCONFIGDIR="${SLURM_TMPDIR:-$out}/mpl-${SLURM_JOB_ID:-manual}"
if [[ "$mode" == train || "$mode" == evaluate ]]; then
    exec "$runtime/envs/sonogym/bin/python" "$case_dir/fit_eval.py" "$root" "$out" "$mode" "$@"
fi
if [[ "$mode" == pilot && ! -s "$out/frozen.sha256" ]]; then
    "$runtime/envs/sonogym/bin/python" "$case_dir/campaign.py" "$root" "$out" "$runtime" freeze
fi
exec "$runtime/envs/sonogym/bin/python" "$case_dir/campaign.py" "$root" "$out" "$runtime" "$mode" "$@"

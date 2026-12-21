#!/usr/bin/env bash
#SBATCH --job-name=sg-v42-anatomy-factorial
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --gpus=l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=18G
#SBATCH --time=00:30:00
#SBATCH --output=artifacts/stage1-v42/anatomy/job-%j.log
set -euo pipefail
repo=$PWD
shared=${SONOGYM_SHARED:-$(dirname "$repo")}
blue=${SONOGYM_BLUE:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym}
runtime="${blue}-runtime"
base=experiments/multi_anatomy/stage1_v42
out="$repo/artifacts/stage1-v42/anatomy"
lineage="$repo/artifacts/stage1-v42/lineage"
export V42_ANATOMY_CACHE="$lineage/dual" V42_ANATOMY_OUT="$out/dual_clean" V42_POLICY_BANK="$out/clean"
bash "$base/anatomy/run.sbatch" clean transfer score
export PYTHONPATH="$runtime/envs/stage1-python:$repo:$repo/workflows/two_stage_navigation:$repo/source/spinal_surgery/spinal_surgery/evaluation"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum "$base/anatomy/factorial.py" > "$out/dual_clean/factorial-source-$SLURM_JOB_ID.sha256"
"$runtime/envs/sonogym/bin/python" -m experiments.multi_anatomy.stage1_v42.anatomy.factorial \
  --protocol "$base/coordinator/protocol.json" --folds "$shared/cssalt-sonogym-v41/artifacts/stage1-v41/volumetric_instances/cache/folds.json" \
  --lineage "$lineage" --scratch-maps "$out/clean" --dual-maps "$out/dual_clean" \
  --reference "$blue/artifacts/stage1-model-b-v17-20261211/evaluation" --output "$out/factorial"

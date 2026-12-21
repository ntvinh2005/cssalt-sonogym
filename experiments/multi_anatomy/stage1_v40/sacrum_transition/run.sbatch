#!/usr/bin/env bash
#SBATCH --job-name=sg-v40-sacrum
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=00:44:00
#SBATCH --output=artifacts/stage1-v40/sacrum_transition/slurm-%j.log
set -euo pipefail
repo=$PWD
shared=${SONOGYM_SHARED:-$(dirname "$repo")}
blue=${SONOGYM_BLUE:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym}
runtime=${SONOGYM_RUNTIME:-"${blue}-runtime"}
global="$repo/artifacts/stage1-v40/global_vertebra/cache"
out="$repo/artifacts/stage1-v40/sacrum_transition"
reference="$blue/artifacts/stage1-model-b-v17-20261211/evaluation"
export PYTHONPATH="$runtime/envs/stage1-python:$repo:$repo/workflows/two_stage_navigation:$repo/source/spinal_surgery/spinal_surgery/evaluation"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum experiments/multi_anatomy/stage1_v40/sacrum_transition/{*.py,run.sbatch} > "$out/source-$SLURM_JOB_ID.sha256"
echo "git_base=$(git rev-parse HEAD)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
folds=${V40_FOLDS:-"$global/folds.json"}
python="$runtime/envs/sonogym/bin/python"
cli=(--cache "$global" --folds "$folds" --output "$out" --reference "$reference")
module=experiments.multi_anatomy.stage1_v40.sacrum_transition
"$python" -m "$module.train" prepare "${cli[@]}"
for mode in boundary transition; do
  "$python" -m "$module.train" train "${cli[@]}" --mode "$mode" --epochs 80 --patience 12 --seed 40093
  "$python" -m "$module.train" infer "${cli[@]}" --mode "$mode"
done
"$python" -m "$module.evaluate" --cache "$global" --output "$out" --reference "$reference" --shared "$shared"

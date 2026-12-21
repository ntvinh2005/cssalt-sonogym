#!/usr/bin/env bash
#SBATCH --job-name=sg-v40-e2-p2
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=00:24:00
#SBATCH --output=artifacts/stage1-v40/retrospective_p2/%x-%j.log
set -euo pipefail
shared=${V40_SHARED:-/orange/lampotan/shared/vinhnguyen1}
root=${V40_HISTORICAL:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts}
runtime=${V40_RUNTIME:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime}
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$runtime/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
out=artifacts/stage1-v40/retrospective_p2
work=experiments/multi_anatomy/stage1_v40/integration/retrospective_p2
sha256sum "$work/"{run.py,run.sbatch}
args=(--root "$root" --shared "$shared" --v4 "$shared/cssalt-sonogym-model-a-v4/artifacts/model-a-v4"
      --adapt-fit artifacts/stage1-v40/model_a_adaptation/fits/finetune/fold_00 --output "$out")
for phase in actor evaluate; do
  "$runtime/envs/sonogym/bin/python" -m experiments.multi_anatomy.stage1_v40.integration.retrospective_p2.run "$phase" "${args[@]}"
done

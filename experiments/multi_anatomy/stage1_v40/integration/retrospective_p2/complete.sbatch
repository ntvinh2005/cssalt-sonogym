#!/usr/bin/env bash
#SBATCH --job-name=sg-v40-e8
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=00:27:00
#SBATCH --output=artifacts/stage1-v40/retrospective_complete/%x-%j.log
set -euo pipefail
shared=${V40_SHARED:-/orange/lampotan/shared/vinhnguyen1}
root=${V40_HISTORICAL:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts}
runtime=${V40_RUNTIME:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime}
v4="$shared/cssalt-sonogym-model-a-v4"
b_src="$PWD/experiments/multi_anatomy/stage1_v40/surface_verifier"
a_src="$PWD/experiments/multi_anatomy/stage1_v39/model_a"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$runtime/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation:$b_src:$a_src:$v4/experiments/multi_anatomy/stage1_model_a_v4:$v4/experiments/multi_anatomy/stage1_model_a_domain_randomization"
work=experiments/multi_anatomy/stage1_v40/integration/retrospective_p2
out=artifacts/stage1-v40/retrospective_complete
sha256sum "$work/"{run.py,verifier.py,complete.py,complete.sbatch} "$b_src/simulation_adapter.py"
args=(--root "$root" --shared "$shared" --v4 "$v4/artifacts/model-a-v4"
      --adapt-fit artifacts/stage1-v40/model_a_adaptation/fits/finetune/fold_00 --output "$out"
      --e2 artifacts/stage1-v40/retrospective_p2 --e3 artifacts/stage1-v40/retrospective_p2_verifier
      --verifier artifacts/stage1-v40/surface_verifier/loso --c-root artifacts/stage1-v40/global_vertebra
      --d-root artifacts/stage1-v40/sacrum_transition --spacing artifacts/stage1-v40/integration/spacing_by_fold.json)
for phase in actor evaluate; do
  "$runtime/envs/sonogym/bin/python" -m experiments.multi_anatomy.stage1_v40.integration.retrospective_p2.complete "$phase" "${args[@]}"
done

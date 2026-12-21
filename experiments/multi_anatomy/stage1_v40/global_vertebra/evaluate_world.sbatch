#!/usr/bin/env bash
#SBATCH --job-name=sg-v40-c-world
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-dev,hpg-default
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:12:00
#SBATCH --output=artifacts/stage1-v40/global_vertebra/%x-%j.log
set -euo pipefail
runtime=${V40_RUNTIME:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime}
historical=${V40_HISTORICAL:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts}
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$runtime/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
out=artifacts/stage1-v40/global_vertebra
sha256sum experiments/multi_anatomy/stage1_v40/global_vertebra/evaluate.py
for model in c2 c3 c2r; do
  if [[ $(find "$out/$model" -maxdepth 1 -name 'fold-*_receipt.json' 2>/dev/null | wc -l) -eq 5 ]]; then
    "$runtime/envs/sonogym/bin/python" -m experiments.multi_anatomy.stage1_v40.global_vertebra.evaluate \
      --cache "$out/cache" --predictions "$out/$model" --output "$out/$model/evaluation_world" --historical "$historical"
  fi
done
test -s "$out/c2/evaluation_world/summary.json" || test -s "$out/c3/evaluation_world/summary.json"

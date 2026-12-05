#!/usr/bin/env bash
#SBATCH --job-name=sg-b-v5
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
set -euo pipefail
runtime="${1:?Runtime}"
source_data="${2:?Landmark study}"
out="${3:?V5 output}"
python="$runtime/envs/sonogym/bin/python"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH="$runtime/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/sonogym-v5-$SLURM_JOB_ID"
"$python" -m unittest -v tests/test_stage1_landmark_v5.py tests/test_stage1_landmark_v4.py |& tee "$out/regression.txt"
"$python" -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_properties(0))'
for spec in S2:61 S0:61 S1:61 S2-common:61 S3:61 S2:113 S2:257; do
  arm="${spec%:*}"
  seed="${spec#*:}"
  if [[ ! -f "$out/models/$arm-$seed/frozen.json" ]]; then
    "$python" -m workflows.multi_anatomy.stage1_landmark_v5_model fit "$source_data" "$out" --arm "$arm" --seed "$seed" --device cuda
  fi
done
"$python" -m workflows.multi_anatomy.stage1_landmark_v5_model infer "$source_data" "$out" --device cuda

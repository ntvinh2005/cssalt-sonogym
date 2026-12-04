#!/usr/bin/env bash
#SBATCH --job-name=sg-scale-train
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:l4:1
#SBATCH --mem=12G
#SBATCH --time=00:40:00
set -euo pipefail
runtime="${1:?Pinned runtime}"
study="${2:?Campaign directory}"
prior="${3:?Frozen R4 study}"
deadline="${4:?Absolute compute cutoff}"
python="$runtime/envs/sonogym/bin/python"
export PYTHONPATH="$runtime/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 PYTHONNOUSERSITE=1 MPLBACKEND=Agg
git rev-parse HEAD > "$study/training_commit.txt"
git status --short > "$study/training_git_status.txt"
"$python" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(), flush=True)'
"$python" -m unittest -v tests/test_stage1_scaled_surface.py tests/test_stage1_multilane.py tests/test_stage1_learned_surface.py 2>&1 | tee "$study/regression.txt"
"$python" -u -m workflows.multi_anatomy.stage1_scaled_surface frozen "$study" "$prior" --cutoff "$deadline"
"$python" -u -m workflows.multi_anatomy.stage1_scaled_surface expanded "$study" "$prior" --cutoff "$deadline"

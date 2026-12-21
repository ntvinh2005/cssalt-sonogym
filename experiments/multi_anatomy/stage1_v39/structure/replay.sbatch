#!/usr/bin/env bash
#SBATCH --job-name=sg-v39-C0-replay
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:18:00
#SBATCH --output=artifacts/stage1-v39/structure/%x_%j.log

set -euo pipefail
: "${STRUCTURE_SHARED:?missing shared artifact root}"
: "${STRUCTURE_RUNTIME:?missing SonoGym runtime}"
: "${STRUCTURE_REFERENCE:?missing V17 fixed evaluation directory}"

export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$STRUCTURE_RUNTIME/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
"$STRUCTURE_RUNTIME/envs/sonogym/bin/python" experiments/multi_anatomy/stage1_v39/structure/replay.py \
    --shared "$STRUCTURE_SHARED" --reference "$STRUCTURE_REFERENCE" --output artifacts/stage1-v39/structure

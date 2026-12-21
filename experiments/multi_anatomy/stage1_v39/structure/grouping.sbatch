#!/usr/bin/env bash
#SBATCH --job-name=sg-v39-C1-C3-pilot
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=artifacts/stage1-v39/structure/%x_%j.log

set -euo pipefail
: "${STRUCTURE_SHARED:?missing shared artifact root}"
: "${STRUCTURE_RUNTIME:?missing SonoGym runtime}"
: "${STRUCTURE_REFERENCE:?missing V17 fixed evaluation directory}"

export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$STRUCTURE_RUNTIME/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
work=experiments/multi_anatomy/stage1_v39/structure
out=artifacts/stage1-v39/structure
history="$(dirname "$(dirname "$STRUCTURE_REFERENCE")")"
python="$STRUCTURE_RUNTIME/envs/sonogym/bin/python"
mkdir -p "$out/actor"
"$python" "$work/grouping_replay.py" actor --shared "$STRUCTURE_SHARED" --output "$out/actor" --historical-root "$history"
"$python" "$work/grouping_replay.py" evaluate --shared "$STRUCTURE_SHARED" --output "$out/actor" --reference "$STRUCTURE_REFERENCE"
"$python" "$work/views.py" --shared "$STRUCTURE_SHARED" --output "$out" --historical-root "$history"

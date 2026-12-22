#!/bin/bash
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=2
#SBATCH --mem=20G
#SBATCH --time=02:00:00
#SBATCH --output=artifacts/stage1-v43-1/%j.log
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source experiments/multi_anatomy/stage1_v43/simulation_data/environment.sh
export OLD43="$shared/cssalt-sonogym-v43/artifacts/stage1-v43" BLUE="$blue" SHARED="$shared" FOLDS="$folds" PREV="$previous"
export REV=$(git rev-parse HEAD)
export PYTHONPATH="$PYTHONPATH:$exp/stage1_v41/model_a_architectures:$exp/stage1_v41/temporal_detector"
echo "$REV $SLURM_JOB_ID $*"
"$python" -m "experiments.multi_anatomy.stage1_v43_1.$1" "${@:2}"

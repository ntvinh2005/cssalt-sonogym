#!/bin/bash
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=2
#SBATCH --nodes=1
#SBATCH --mem=18G
#SBATCH --time=06:00:00
#SBATCH --output=artifacts/stage1-v44-1/%j.log
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source experiments/multi_anatomy/stage1_v43/simulation_data/environment.sh
export OLD43="$shared/cssalt-sonogym-v43/artifacts/stage1-v43" BLUE="$blue" SHARED="$shared" FOLDS="$folds" PREV="$previous"
export REV=$(git rev-parse HEAD)
export PYTHONNOUSERSITE=1 V4="$v4/artifacts/model-a-v4" RUNTIME="$runtime"
export MPLCONFIGDIR="$repository/artifacts/stage1-v44-1/mpl-$SLURM_JOB_ID"
export PYTHONPATH="$PYTHONPATH:$v4/experiments/multi_anatomy/stage1_model_a_domain_randomization"
echo "$REV $SLURM_JOB_ID $*"
"$python" -m "experiments.multi_anatomy.stage1_v44_1.$1" "${@:2}"

#!/usr/bin/env bash
#SBATCH --job-name=v43-sim-fit
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --gpus=l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=artifacts/stage1-v43/simulation/fit-%j.log
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
v43_experiment=experiments/multi_anatomy/stage1_v43
source "$v43_experiment/simulation_data/environment.sh"
protocol="$v43_experiment/coordinator/protocol.json"
git cat-file -e "HEAD:$protocol"
git diff --exit-code HEAD -- "$protocol"
exec "$python" -m experiments.multi_anatomy.stage1_v43.simulation.train \
  --historical "$blue" --folds "$folds" --artifact-labels "$data_out" --initial "$previous/scratch.pt" \
  --protocol "$protocol" --output "${data_out%/simulation_data}/simulation" "$@"

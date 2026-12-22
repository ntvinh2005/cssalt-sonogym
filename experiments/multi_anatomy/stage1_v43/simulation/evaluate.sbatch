#!/usr/bin/env bash
#SBATCH --job-name=v43-sim-eval
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=03:00:00
#SBATCH --output=artifacts/stage1-v43/simulation/eval-%j.log
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
v43=experiments/multi_anatomy/stage1_v43
source "$v43/simulation_data/environment.sh"
protocol="$v43/coordinator/protocol.json"
for source in "$protocol" "$v43/simulation/score.py" "$v43/hybrid/"{model,pool,losses}.py "$v43/simulation_data/bank.py"; do
  git cat-file -e "HEAD:$source"
  git diff --exit-code HEAD -- "$source"
done
output="${data_out%/simulation_data}/simulation"

exec "$python" -m experiments.multi_anatomy.stage1_v43.simulation.score score \
  --historical "$blue/artifacts" --folds "$folds" --data "$data_out" \
  --predictions "$output" --reference "$blue/artifacts/stage1-model-b-v17-20261211/evaluation" \
  --official "$shared/sonogym-v34/repair" --legacy "$shared/sonogym-v32/inventory" \
  --archive-a "$previous/scratch" --output "$output/report" --device cpu "$@"

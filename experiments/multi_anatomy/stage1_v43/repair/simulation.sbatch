#!/usr/bin/env bash
#SBATCH --job-name=v43-anatomy-repair
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --gpus=l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --output=artifacts/stage1-v43/repair/simulation-%j.log
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
v43=experiments/multi_anatomy/stage1_v43
source "$v43/simulation_data/environment.sh"
protocol="$v43/coordinator/protocol.json"
for file in "$protocol" "$v43/repair/PROTOCOL.md" "$v43/repair/"losses{_anchor,_balanced}.py "$v43/repair/run.py"; do
  git cat-file -e "HEAD:$file"
  git diff --exit-code HEAD -- "$file"
done
study="${data_out%/simulation_data}/repair"
runner=experiments.multi_anatomy.stage1_v43.repair.run
for armtype in anchor balanced; do
  out="$study/$armtype"
  arms=(F)
  if [[ "$armtype" == balanced ]]; then
    arms+=(G)
  fi
  "$python" -m "$runner" "$armtype" fit --historical "$blue/artifacts" --folds "$folds" --artifact-labels "$data_out" \
      --initial "$previous/scratch.pt" --protocol "$protocol" --output "$out" --seeds 43043 \
      --fold-list 0 --arms "${arms[@]}" --pilot
  "$python" -m "$runner" "$armtype" fit --historical "$blue/artifacts" --folds "$folds" --artifact-labels "$data_out" \
      --initial "$previous/scratch.pt" --protocol "$protocol" --output "$out" --seeds 43043 --arms "${arms[@]}"
  "$python" -m "$runner" "$armtype" score predict-all --historical "$blue/artifacts" --folds "$folds" --data "$data_out" \
      --models "$out" --output "$out" --seeds 43043 --arms "${arms[@]}"
  "$python" -m "$runner" "$armtype" score score --historical "$blue/artifacts" --folds "$folds" --data "$data_out" \
      --predictions "$out" --reference "$blue/artifacts/stage1-model-b-v17-20261211/evaluation" \
      --official "$shared/sonogym-v34/repair" --legacy "$shared/sonogym-v32/inventory" \
      --archive-a "$previous/scratch" --output "$out/report" --device cpu --seeds 43043 --arms "${arms[@]}"
done

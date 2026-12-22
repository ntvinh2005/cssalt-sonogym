#!/usr/bin/env bash
#SBATCH --job-name=v43-real-repair
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --gpus=l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=artifacts/stage1-v43/repair/real-%j.log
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
root="${data_out%/simulation_data}"
repair="$root/repair"
out="$repair/real"
external="${CAVALCANTI_EVALUATOR:-$blue/experiments/multi_anatomy/cavalcanti_zero_shot}"
real_data="${CAVALCANTI_DATA:-$HOME/sonogym-sim2real/experiments/multi_anatomy/cavalcanti_zero_shot/data}"
mkdir -p "$out/fits"
if [[ ! -L "$out/fits/wide_replay" ]]; then ln -s "$root/real/fits/wide_replay" "$out/fits/wide_replay"; fi
[[ $(readlink "$out/fits/wide_replay") == "$root/real/fits/wide_replay" ]]
"$python" -m experiments.multi_anatomy.stage1_v43.repair.run balanced real \
  --v4 "$v4" --v40 "$v40" --external "$external" --data "$real_data" --historical "$blue" \
  --anatomy-folds "$folds" --simulator-artifacts "$data_out" --initial "$previous/scratch.pt" \
  --initial-receipt "$previous/scratch_receipt.json" --roles "$v40/artifacts/stage1-v40/model_a_adaptation/cache/manifest.json" \
  --protocol "$protocol" --output "$out" --context "$shared/cssalt-sonogym-v41/artifacts/stage1-v41/temporal_detector/context"
STAGE1_V43_ARTIFACTS="$repair" bash "$v43/real/runtime.sh" report --verify-predictions --out "$out/evidence_candidate.json"

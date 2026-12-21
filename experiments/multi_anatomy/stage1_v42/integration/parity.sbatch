#!/usr/bin/env bash
#SBATCH --job-name=sg-v42-retro-parity
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --gpus=l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH --output=artifacts/stage1-v42/integration/job-%j.log
set -euo pipefail
source experiments/multi_anatomy/stage1_v42/lineage/environment.sh
v41="$shared/cssalt-sonogym-v41/artifacts/stage1-v41"
knowledge="experiments/multi_anatomy/stage1_v41"
export PYTHONPATH="$PYTHONPATH:$repository/$knowledge/model_a_architectures:$repository/$knowledge/temporal_detector"
"$python" -m experiments.multi_anatomy.stage1_v42.integration.parity --root "$blue/artifacts" --v4 "$v4/artifacts/model-a-v4" \
  --adapt-fit "$v40/artifacts/stage1-v40/model_a_adaptation/fits/finetune/fold_00" --v41 "$v41" \
  --roster "$v40/artifacts/stage1-v40/model_a_adaptation/cache/manifest.json" --output "$study_root/integration"

#!/usr/bin/env bash
set -euo pipefail
umask 077
repo=$(git rev-parse --show-toplevel)
cd "$repo"
blue="${SONOGYM_BLUE:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym}"
shared="${SONOGYM_SHARED:-/orange/lampotan/shared/vinhnguyen1}"
v4="${SONOGYM_V4:-$shared/cssalt-sonogym-model-a-v4}"
v39="$shared/cssalt-sonogym-v39"
v40="$shared/cssalt-sonogym-v40"
v41="$shared/cssalt-sonogym-v41"
v42="$shared/cssalt-sonogym-v42"
runtime="${SONOGYM_RUNTIME:-$blue-runtime}"
external="${CAVALCANTI_EVALUATOR:-$blue/experiments/multi_anatomy/cavalcanti_zero_shot}"
data="${CAVALCANTI_DATA:-$HOME/sonogym-sim2real/experiments/multi_anatomy/cavalcanti_zero_shot/data}"
study="${STAGE1_V43_ARTIFACTS:-$repo/artifacts/stage1-v43}"
exp="$repo/experiments/multi_anatomy"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="$runtime/envs/stage1-python:$repo:$repo/workflows/two_stage_navigation:$repo/source/spinal_surgery/spinal_surgery/evaluation:$v4/experiments/multi_anatomy/stage1_model_a_v4:$v4/experiments/multi_anatomy/stage1_model_a_domain_randomization:$v39/experiments/multi_anatomy/stage1_v39/model_a:$v40/experiments/multi_anatomy/stage1_v40/model_a_adaptation:$exp/stage1_v41/data_efficiency:$exp/stage1_v41/external_segmentation:$exp/stage1_v42/real"
action="$1"
shift
python="$runtime/envs/sonogym/bin/python"
if [[ "$action" == test ]]; then
  exec "$python" -m unittest -v experiments.multi_anatomy.stage1_v43.real.test_contract
fi
if [[ "$action" == fit ]]; then
  git cat-file -e HEAD:experiments/multi_anatomy/stage1_v43/coordinator/protocol.json
  git diff --exit-code HEAD -- experiments/multi_anatomy/stage1_v43/coordinator/protocol.json
fi
if [[ "$action" == report ]]; then
  exec "$python" -m experiments.multi_anatomy.stage1_v43.real.report \
    --results "$study/real" --archive "$v42/artifacts/stage1-v42/real/scored_private.json" \
    --v4 "$v4" --v40 "$v40" --external "$external" --data "$data" "$@"
fi
exec "$python" -m experiments.multi_anatomy.stage1_v43.real.train "$action" \
  --v4 "$v4" --v40 "$v40" --external "$external" --data "$data" --historical "$blue" \
  --anatomy-folds "$v40/artifacts/stage1-v40/global_vertebra/cache/folds.json" \
  --simulator-artifacts "$study/simulation_data" --initial "$v42/artifacts/stage1-v42/lineage/scratch.pt" \
  --initial-receipt "$v42/artifacts/stage1-v42/lineage/scratch_receipt.json" \
  --roles "$v40/artifacts/stage1-v40/model_a_adaptation/cache/manifest.json" \
  --protocol "$exp/stage1_v43/coordinator/protocol.json" --output "$study/real" \
  --context "$v41/artifacts/stage1-v41/temporal_detector/context" "$@"

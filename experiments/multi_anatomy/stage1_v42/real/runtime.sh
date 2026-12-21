#!/usr/bin/env bash
set -euo pipefail
repo="$PWD"
v42="$repo/experiments/multi_anatomy/stage1_v42/real"
blue="${SONOGYM_BLUE:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym}"
orange="${SONOGYM_ORANGE:-$(dirname "$repo")}"
v4="${SONOGYM_V4:-$orange/cssalt-sonogym-model-a-v4}"
v39="${SONOGYM_V39:-$orange/cssalt-sonogym-v39}"
v40="${SONOGYM_V40:-$orange/cssalt-sonogym-v40}"
v41="${SONOGYM_V41:-$orange/cssalt-sonogym-v41}"
prior="${SONOGYM_DR:-$orange/cssalt-sonogym-model-a-domain-randomization}"
runtime="${SONOGYM_RUNTIME:-${blue}-runtime}"
external="${CAVALCANTI_EVALUATOR:-$blue/experiments/multi_anatomy/cavalcanti_zero_shot}"
data="${CAVALCANTI_DATA:-$HOME/sonogym-sim2real/experiments/multi_anatomy/cavalcanti_zero_shot/data}"
historic="$v40/experiments/multi_anatomy/stage1_v40/model_a_adaptation"
local_v41="$repo/experiments/multi_anatomy/stage1_v41"
output="$repo/artifacts/stage1-v42/real"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$runtime/envs/stage1-python:$repo:$v4/workflows/two_stage_navigation:$v4/source/spinal_surgery/spinal_surgery/evaluation:$v4/experiments/multi_anatomy/stage1_model_a_v4:$v4/experiments/multi_anatomy/stage1_model_a_domain_randomization:$v39/experiments/multi_anatomy/stage1_v39/model_a:$historic:$local_v41/data_efficiency:$local_v41/external_segmentation:$v42"
mkdir -p "$output"
program="$1"
shift
if [[ "$program" == test_lane ]]; then
  exec "$runtime/envs/sonogym/bin/python" -m unittest -v test_lane
fi
exec "$runtime/envs/sonogym/bin/python" "$v42/$program.py" --v4 "$v4" --root "$blue/artifacts" --prior "$prior/artifacts/model-a-domain-randomization" --external "$external" --data "$data" --output "$output" --v39 "$v39" --v40 "$v40" --native "$v41/artifacts/stage1-v41/external_segmentation" "$@"

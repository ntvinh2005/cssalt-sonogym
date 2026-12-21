#!/usr/bin/env bash
set -euo pipefail
repo="$PWD"
model_a="$repo/experiments/multi_anatomy/stage1_v39/model_a"
blue="${SONOGYM_BLUE:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym}"
v4="${SONOGYM_V4:-/orange/lampotan/shared/vinhnguyen1/cssalt-sonogym-model-a-v4}"
prior="${SONOGYM_DR:-/orange/lampotan/shared/vinhnguyen1/cssalt-sonogym-model-a-domain-randomization}"
runtime="${SONOGYM_RUNTIME:-${blue}-runtime}"
external="${CAVALCANTI_EVALUATOR:-$blue/experiments/multi_anatomy/cavalcanti_zero_shot}"
data="${CAVALCANTI_DATA:-$HOME/sonogym-sim2real/experiments/multi_anatomy/cavalcanti_zero_shot/data}"
output="$repo/artifacts/stage1-v39/model_a"
mkdir -p "$output"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$runtime/envs/stage1-python:$v4:$v4/workflows/two_stage_navigation:$v4/source/spinal_surgery/spinal_surgery/evaluation:$v4/experiments/multi_anatomy/stage1_model_a_v4:$v4/experiments/multi_anatomy/stage1_model_a_domain_randomization:$model_a"
cd "$v4"
program="$1"
shift
exec "$runtime/envs/sonogym/bin/python" "$model_a/$program.py" \
    --v4 "$v4" --root "$blue/artifacts" --prior "$prior/artifacts/model-a-domain-randomization" \
    --external "$external" --data "$data" --output "$output" "$@"

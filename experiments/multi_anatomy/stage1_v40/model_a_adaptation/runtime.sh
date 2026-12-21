#!/usr/bin/env bash
set -euo pipefail
repo="$PWD"
base="$repo/experiments/multi_anatomy/stage1_v40/model_a_adaptation"
blue="${SONOGYM_BLUE:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym}"
orange="${SONOGYM_ORANGE:-/orange/lampotan/shared/vinhnguyen1}"
v4="${SONOGYM_V4:-$orange/cssalt-sonogym-model-a-v4}"
prior="${SONOGYM_DR:-$orange/cssalt-sonogym-model-a-domain-randomization}"
v39="${SONOGYM_V39:-$orange/cssalt-sonogym-v39}"
runtime="${SONOGYM_RUNTIME:-${blue}-runtime}"
external="${CAVALCANTI_EVALUATOR:-$blue/experiments/multi_anatomy/cavalcanti_zero_shot}"
data="${CAVALCANTI_DATA:-$HOME/sonogym-sim2real/experiments/multi_anatomy/cavalcanti_zero_shot/data}"
output="$repo/artifacts/stage1-v40/model_a_adaptation"
mkdir -p "$output"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$runtime/envs/stage1-python:$v4:$v4/workflows/two_stage_navigation:$v4/source/spinal_surgery/spinal_surgery/evaluation:$v4/experiments/multi_anatomy/stage1_model_a_v4:$v4/experiments/multi_anatomy/stage1_model_a_domain_randomization:$v39/experiments/multi_anatomy/stage1_v39/model_a:$base"
cd "$v4"
program="$1"
shift
# Resolve the archived flat V4 imports before the V40 train.py module.
exec "$runtime/envs/sonogym/bin/python" -c 'import runpy, sys; runpy.run_path(sys.argv.pop(1), run_name="__main__")' "$base/$program.py" --v4 "$v4" --root "$blue/artifacts" --prior "$prior/artifacts/model-a-domain-randomization" --external "$external" --data "$data" --output "$output" --v39 "$v39" "$@"

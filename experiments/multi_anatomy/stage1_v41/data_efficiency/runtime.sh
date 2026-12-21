#!/usr/bin/env bash
set -euo pipefail
repo="$PWD"
main="$repo/experiments/multi_anatomy/stage1_v41/data_efficiency"
blue="${SONOGYM_BLUE:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym}"
orange="${SONOGYM_ORANGE:-/orange/lampotan/shared/vinhnguyen1}"
v4="${SONOGYM_V4:-$orange/cssalt-sonogym-model-a-v4}"
v39="${SONOGYM_V39:-$orange/cssalt-sonogym-v39}"
v40="${SONOGYM_V40:-$orange/cssalt-sonogym-v40}"
prior="${SONOGYM_DR:-$orange/cssalt-sonogym-model-a-domain-randomization}"
runtime="${SONOGYM_RUNTIME:-${blue}-runtime}"
external="${CAVALCANTI_EVALUATOR:-$blue/experiments/multi_anatomy/cavalcanti_zero_shot}"
data="${CAVALCANTI_DATA:-$HOME/sonogym-sim2real/experiments/multi_anatomy/cavalcanti_zero_shot/data}"
output="$repo/artifacts/stage1-v41/data_efficiency"
mkdir -p "$output"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
historic="$v40/experiments/multi_anatomy/stage1_v40/model_a_adaptation"
local_arch="$repo/experiments/multi_anatomy/stage1_v41/model_a_architectures"
export PYTHONPATH="$runtime/envs/stage1-python:$v4:$v4/workflows/two_stage_navigation:$v4/source/spinal_surgery/spinal_surgery/evaluation:$v4/experiments/multi_anatomy/stage1_model_a_v4:$v4/experiments/multi_anatomy/stage1_model_a_domain_randomization:$v39/experiments/multi_anatomy/stage1_v39/model_a:$historic:$main:$local_arch"
cd "$v4"
program="$1"
shift
exec "$runtime/envs/sonogym/bin/python" -c 'import runpy, sys; runpy.run_path(sys.argv.pop(1), run_name="__main__")' "$main/$program.py" --v4 "$v4" --root "$blue/artifacts" --prior "$prior/artifacts/model-a-domain-randomization" --external "$external" --data "$data" --output "$output" --v39 "$v39" --v40 "$v40" "$@"

#!/usr/bin/env bash
set -euo pipefail
repo=$PWD
here="$repo/experiments/multi_anatomy/stage1_v41/temporal_detector"
blue=${SONOGYM_BLUE:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym}
orange=${SONOGYM_ORANGE:-/orange/lampotan/shared/vinhnguyen1}
v4=${SONOGYM_V4:-$orange/cssalt-sonogym-model-a-v4}
v39=${SONOGYM_V39:-$orange/cssalt-sonogym-v39}
v40=${SONOGYM_V40:-$orange/cssalt-sonogym-v40}
prior=${SONOGYM_DR:-$orange/cssalt-sonogym-model-a-domain-randomization}
runtime=${SONOGYM_RUNTIME:-${blue}-runtime}
external=${CAVALCANTI_EVALUATOR:-$blue/experiments/multi_anatomy/cavalcanti_zero_shot}
data=${CAVALCANTI_DATA:-$HOME/sonogym-sim2real/experiments/multi_anatomy/cavalcanti_zero_shot/data}
cache="$v40/artifacts/stage1-v40/model_a_adaptation/cache"
output="$repo/artifacts/stage1-v41/temporal_detector"
mkdir -p "$output"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH="$runtime/envs/stage1-python:$v4:$v4/workflows/two_stage_navigation:$v4/source/spinal_surgery/spinal_surgery/evaluation:$v4/experiments/multi_anatomy/stage1_model_a_v4:$v4/experiments/multi_anatomy/stage1_model_a_domain_randomization:$v39/experiments/multi_anatomy/stage1_v39/model_a:$v40/experiments/multi_anatomy/stage1_v40/model_a_adaptation:$v40/experiments/multi_anatomy/stage1_v40/surface_verifier:$here"
case "$1" in
  prepare)
    exec "$runtime/envs/sonogym/bin/python" "$here/prepare_context.py" --v4 "$v4" --external "$external" --data "$data" --cache "$cache" --output "$output/context"
    ;;
  fit)
    shift
    exec "$runtime/envs/sonogym/bin/python" "$here/fit_temporal.py" --v4 "$v4" --external "$external" --data "$data" --cache "$cache" --context "$output/context" --output "$output" --root "$blue/artifacts" --prior "$prior/artifacts/model-a-domain-randomization" "$@"
    ;;
  illustrate)
    export MPLCONFIGDIR="$output/.mpl"
    exec "$runtime/envs/sonogym/bin/python" "$here/illustrate.py" --v4 "$v4" --external "$external" --data "$data" --cache "$cache" --run "$output"
    ;;
  test)
    exec "$runtime/envs/sonogym/bin/python" "$here/test_contract.py"
    ;;
esac

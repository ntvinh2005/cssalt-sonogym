#!/usr/bin/env bash
set -euo pipefail
repo=$PWD
orange=${SONOGYM_ORANGE:-$(dirname "$repo")}
blue=${SONOGYM_BLUE:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym}
runtime=${SONOGYM_RUNTIME:-"${blue}-runtime"}
v4="$orange/cssalt-sonogym-model-a-v4"
v39="$orange/cssalt-sonogym-v39"
archived="$orange/cssalt-sonogym-v40/artifacts/stage1-v40/model_a_adaptation"
external=${CAVALCANTI_EVALUATOR:-"$blue/experiments/multi_anatomy/cavalcanti_zero_shot"}
dataset=${CAVALCANTI_DATA:-"$HOME/sonogym-sim2real/experiments/multi_anatomy/cavalcanti_zero_shot/data"}
output="$repo/artifacts/stage1-v41/external_segmentation"
sources="$repo/artifacts/stage1-v41/external_source"
script="$repo/experiments/multi_anatomy/stage1_v41/external_segmentation/run.py"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$sources/packages:$runtime/envs/stage1-python:$v4:$v4/workflows/two_stage_navigation:$v4/source/spinal_surgery/spinal_surgery/evaluation:$v4/experiments/multi_anatomy/stage1_model_a_v4:$v4/experiments/multi_anatomy/stage1_model_a_domain_randomization:$v39/experiments/multi_anatomy/stage1_v39/model_a:$repo/experiments/multi_anatomy/stage1_v40/model_a_adaptation"
exec "$runtime/envs/sonogym/bin/python" "$script" --v4 "$v4" --root "$blue/artifacts" --prior "$orange/cssalt-sonogym-model-a-domain-randomization/artifacts/model-a-domain-randomization" --external "$external" --data "$dataset" --output "$output" --v39 "$v39" --archived "$archived" --sources "$sources" "$@"

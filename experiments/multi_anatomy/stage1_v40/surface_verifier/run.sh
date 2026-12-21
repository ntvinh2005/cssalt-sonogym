#!/usr/bin/env bash
set -euo pipefail
repo=$PWD
source_dir="$repo/experiments/multi_anatomy/stage1_v40/surface_verifier"
blue=${SONOGYM_BLUE:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym}
orange=${SONOGYM_ORANGE:-/orange/lampotan/shared/vinhnguyen1}
v4=${SONOGYM_V4:-$orange/cssalt-sonogym-model-a-v4}
v39=${SONOGYM_V39:-$orange/cssalt-sonogym-v39}
prior=${SONOGYM_DR:-$orange/cssalt-sonogym-model-a-domain-randomization}
runtime=${SONOGYM_RUNTIME:-${blue}-runtime}
external=${CAVALCANTI_EVALUATOR:-$blue/experiments/multi_anatomy/cavalcanti_zero_shot}
data=${CAVALCANTI_DATA:-$HOME/sonogym-sim2real/experiments/multi_anatomy/cavalcanti_zero_shot/data}
out="$repo/artifacts/stage1-v40/surface_verifier"
extra="$repo/artifacts/stage1-v40/model_a_adaptation/source"
python="$runtime/envs/sonogym/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$runtime/envs/stage1-python:$v4:$v4/workflows/two_stage_navigation:$v4/source/spinal_surgery/spinal_surgery/evaluation:$v4/experiments/multi_anatomy/stage1_model_a_v4:$v4/experiments/multi_anatomy/stage1_model_a_domain_randomization:$v39/experiments/multi_anatomy/stage1_v39/model_a:$source_dir"
mkdir -p "$out"
phase=$1
shift
cd "$v4"
case "$phase" in
    prepare)
        "$python" "$source_dir/prepare.py" --v4 "$v4" --v39 "$v39" --root "$blue/artifacts" \
            --prior "$prior/artifacts/model-a-domain-randomization" --external "$external" --data "$data" \
            --extra "$extra" --output "$out/cache" "$@"
        ;;
    test)
        "$python" "$source_dir/test_contract.py" "$@"
        ;;
    context_ablation)
        "$python" "$source_dir/context_ablation.py" --cache "$out/cache" --output "$out/context_ablation" "$@"
        ;;
    composed)
        "$python" "$source_dir/composed.py" --v4 "$v4" --external "$external" --data "$data" \
            --verifier "$out" --adaptation "$repo/artifacts/stage1-v40/model_a_adaptation" "$@"
        ;;
    train)
        "$python" "$source_dir/fit_verifier.py" --cache "$out/cache" --output "$out/${V40_VERIFIER_RUN:-loso}" "$@"
        ;;
    *)
        echo "Unknown V40 surface-verifier phase $phase" >&2
        exit 2
        ;;
esac

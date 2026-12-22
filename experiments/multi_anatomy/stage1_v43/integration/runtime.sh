#!/usr/bin/env bash
set -euo pipefail
umask 077
source experiments/multi_anatomy/stage1_v43/simulation_data/environment.sh
base="$repository/experiments/multi_anatomy"
study="${STAGE1_V43_ARTIFACTS:-$repository/artifacts/stage1-v43}"
historical_integration="$shared/cssalt-sonogym-v42/artifacts/stage1-v42/integration"
export PYTHONPATH="$PYTHONPATH:$base/stage1_v41/model_a_architectures:$base/stage1_v41/temporal_detector"
if [[ "$1" == test ]]; then
    exec "$python" -m experiments.multi_anatomy.stage1_v43.integration.test_retrospective
fi
if [[ "$1" == breakdown ]]; then
    exec "$python" -m experiments.multi_anatomy.stage1_v43.integration.breakdown \
        --result "$study/integration" --archive "$historical_integration" --historical "$blue/artifacts"
fi
rt_args=(--root "$blue/artifacts" --v4 "$v4/artifacts/model-a-v4"
    --adapt-fit "$v40/artifacts/stage1-v40/model_a_adaptation/fits/finetune/fold_00"
    --archive "$historical_integration" --v41 "$shared/cssalt-sonogym-v41/artifacts/stage1-v41"
    --real "$study/real" --roster "$v40/artifacts/stage1-v40/model_a_adaptation/cache/manifest.json"
    --output "$study/integration" --anatomy-folds "$folds" --simulator-data "$data_out"
    --scratch-lineage "$previous" --reserve "$reserved" --protocol "$base/stage1_v43/coordinator/protocol.json")
"$python" -m experiments.multi_anatomy.stage1_v43.integration.retrospective "$1" "${rt_args[@]}"

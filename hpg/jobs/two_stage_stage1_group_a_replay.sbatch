#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=00:08:00
set -euo pipefail
runtime="${1:?}"
archive="${2:?}"
output="${3:?}"
mkdir -p "$output"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$runtime/envs/stage1-python:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
py="$runtime/envs/sonogym/bin/python"
stem=stage1_group_a_confirmation
actor="$archive/context/${stem}_actor_protocol_v1.yaml"
evaluation="$archive/context/${stem}_evaluation_protocol_v1.yaml"
cmd=("$py" workflows/two_stage_navigation/run_stage1_group_a_confirmation.py)
"${cmd[@]}" actor --actor-protocol "$actor" --capture-root "$archive" --output "$output/actor_results.json"
"${cmd[@]}" evaluate --actor-protocol "$actor" --evaluation-protocol "$evaluation" --capture-root "$archive" --actor-result "$output/actor_results.json" --output "$output/evaluation_report.json"
"$py" workflows/multi_anatomy/stage1_replay_receipt.py "$archive" "$output"

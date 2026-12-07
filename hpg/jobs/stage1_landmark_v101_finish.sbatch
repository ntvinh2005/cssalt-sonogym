#!/usr/bin/env bash
#SBATCH --job-name=sg-v101-finish
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:35:00
set -euo pipefail

project="${1:?SonoGym project root}"
output="${2:?V10.1 data root}"
runtime="${project}-runtime"
artifacts="$project/artifacts"
cpu=(bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime")
reference=("${cpu[@]}" -m workflows.multi_anatomy.stage1_landmark_v101_reference)
benchmark=("${cpu[@]}" -m workflows.multi_anatomy.stage1_landmark_v101_benchmark)

"${reference[@]}" release-actors "$output" "$artifacts/stage1-model-b-v8-2-20261206/release"
"${reference[@]}" release-references "$output" fitting
"${reference[@]}" release-references "$output" calibration
"${benchmark[@]}" development "$artifacts" "$output"
"${benchmark[@]}" held "$artifacts" "$output"
"${reference[@]}" release-references "$output" held --actor-freeze "$output/benchmark/freeze.json"
"${benchmark[@]}" score "$artifacts" "$output"
"${cpu[@]}" -m workflows.multi_anatomy.stage1_landmark_v101_plot "$output/benchmark"

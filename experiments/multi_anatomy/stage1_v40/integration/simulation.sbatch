#!/usr/bin/env bash
#SBATCH --job-name=sg-v40-integrate
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-dev,hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:12:00
#SBATCH --output=artifacts/stage1-v40/integration/slurm-%j.log
set -euo pipefail
repo=$PWD
shared=${SONOGYM_SHARED:-$(dirname "$repo")}
blue=${SONOGYM_BLUE:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym}
runtime=${SONOGYM_RUNTIME:-"${blue}-runtime"}
output="$repo/artifacts/stage1-v40"
mkdir -p "$output/integration"
export PYTHONPATH="$runtime/envs/stage1-python:$repo:$repo/workflows/two_stage_navigation:$repo/source/spinal_surgery/spinal_surgery/evaluation"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python="$runtime/envs/sonogym/bin/python"
sha256sum experiments/multi_anatomy/stage1_v40/integration/simulation.{py,sbatch} > "$output/integration/source-$SLURM_JOB_ID.sha256"
target="$output/integration"
extra=()
if [[ ${1:-} == revision ]]; then
    target="$output/integration_revision"
    extra=(--include-revision)
fi
args=(--shared "$shared" --reference "$blue/artifacts/stage1-model-b-v17-20261211/evaluation"
  --global-run "$output/global_vertebra" --anchor-run "$output/sacrum_transition"
  --v39 "$shared/cssalt-sonogym-v39" --output "$target" "${extra[@]}")
 "$python" -m experiments.multi_anatomy.stage1_v40.sacrum_transition.evaluate --cache "$output/global_vertebra/cache" --reference "$blue/artifacts/stage1-model-b-v17-20261211/evaluation" --output "$output/sacrum_transition" --shared "$shared"
for stage in priors actor score; do
  "$python" -m experiments.multi_anatomy.stage1_v40.integration.simulation "$stage" "${args[@]}"
done

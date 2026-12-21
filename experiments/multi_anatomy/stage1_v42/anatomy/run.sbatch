#!/usr/bin/env bash
#SBATCH --job-name=sg-v42-fragments
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --gpus=l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=18G
#SBATCH --time=01:15:00
#SBATCH --output=artifacts/stage1-v42/anatomy/job-%j.log
set -euo pipefail
repo=$PWD
shared=${SONOGYM_SHARED:-$(dirname "$repo")}
blue=${SONOGYM_BLUE:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym}
runtime="${blue}-runtime"
v41="$shared/cssalt-sonogym-v41/artifacts/stage1-v41"
v40="$shared/cssalt-sonogym-v40/artifacts/stage1-v40"
base=experiments/multi_anatomy/stage1_v42
profile=$1
shift
legacy="$v41/volumetric_instances/cache"
cache=${V42_ANATOMY_CACHE:-"$legacy"}
out=${V42_ANATOMY_OUT:-"$repo/artifacts/stage1-v42/anatomy/$profile"}
mkdir -p "$out"
export PYTHONPATH="$runtime/envs/stage1-python:$repo:$repo/workflows/two_stage_navigation:$repo/source/spinal_surgery/spinal_surgery/evaluation"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum "$base"/anatomy/{train,decode,relations,pointnet,transfer,audit}.py > "$out/source-$SLURM_JOB_ID.sha256"
python="$runtime/envs/sonogym/bin/python"
args=(--profile "$profile" --protocol "$base/coordinator/protocol.json" --shared "$shared" --reference "$blue/artifacts/stage1-model-b-v17-20261211/evaluation" --cache "$cache" --folds "$legacy/folds.json" --v40-cache "$v40/global_vertebra/cache" --pointnet "$v41/pointnet/anchor_coordinate_revision" --output "$out")
if [[ -n ${V42_POLICY_BANK:-} ]]; then args+=(--policy-bank "$V42_POLICY_BANK"); fi
for stage in "$@"; do
  "$python" -m experiments.multi_anatomy.stage1_v42.anatomy.train "$stage" "${args[@]}"
done

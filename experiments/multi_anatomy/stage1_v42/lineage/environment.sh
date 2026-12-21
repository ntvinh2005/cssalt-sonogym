set -euo pipefail
repository=$(git rev-parse --show-toplevel)
cd "$repository"
study_root="${STAGE1_V42_ARTIFACTS:-$repository/artifacts/stage1-v42}"
lane_dir="$study_root/lineage"
shared="${SONOGYM_SHARED:-$(dirname "$repository")}"
blue="${SONOGYM_BLUE:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym}"
runtime="${SONOGYM_RUNTIME:-$blue-runtime}"
python="$runtime/envs/sonogym/bin/python"
v42_package=experiments.multi_anatomy.stage1_v42.lineage
export PYTHONPATH="$runtime/envs/stage1-python:$repository:$repository/workflows/two_stage_navigation:$repository/source/spinal_surgery/spinal_surgery/evaluation:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
v4="${SONOGYM_V4:-$shared/cssalt-sonogym-model-a-v4}"
v39="$shared/cssalt-sonogym-v39"
v40="$shared/cssalt-sonogym-v40"
exp="$repository/experiments/multi_anatomy"
export PYTHONPATH="$PYTHONPATH:$v4/experiments/multi_anatomy/stage1_model_a_v4:$v4/experiments/multi_anatomy/stage1_model_a_domain_randomization:$v39/experiments/multi_anatomy/stage1_v39/model_a:$v40/experiments/multi_anatomy/stage1_v40/model_a_adaptation:$exp/stage1_v41/data_efficiency:$exp/stage1_v41/external_segmentation:$exp/stage1_v42/real"
base=(--out "$lane_dir" --historical "$blue/artifacts")
reconstruct=("${base[@]}" --v4 "$shared/cssalt-sonogym-model-a-v4/artifacts/model-a-v4" --reserve "$shared/cssalt-sonogym-v39/artifacts/stage1-v39/coordinator/inventory/confirmation_shortlist.json")

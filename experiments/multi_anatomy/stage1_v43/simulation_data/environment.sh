set -euo pipefail
repository=$(git rev-parse --show-toplevel)
cd "$repository"
source experiments/multi_anatomy/stage1_v42/lineage/environment.sh
sim_package=experiments.multi_anatomy.stage1_v43.simulation_data
data_out="${STAGE1_V43_ARTIFACTS:-$repository/artifacts/stage1-v43}/simulation_data"
previous="${STAGE1_V42_LINEAGE:-$shared/cssalt-sonogym-v42/artifacts/stage1-v42/lineage}"
folds="$shared/cssalt-sonogym-v40/artifacts/stage1-v40/global_vertebra/cache/folds.json"
reserved="$shared/cssalt-sonogym-v39/artifacts/stage1-v39/coordinator/inventory/confirmation_shortlist.json"
sim_args=(--historical "$blue/artifacts" --folds "$folds" --artifacts "$data_out" --previous "$previous" --reserve "$reserved")

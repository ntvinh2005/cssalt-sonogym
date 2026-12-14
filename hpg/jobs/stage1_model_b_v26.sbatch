#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-dev
#SBATCH --cpus-per-task=1
#SBATCH --mem=14G
#SBATCH --time=01:45:00
set -euo pipefail
runtime="$1"
root="$2"
out="$3"
action="$4"
shift 4
python_stage() {
  bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m "workflows.multi_anatomy.stage1_landmark_v26$1" "$root" "$out" "${@:2}"
}
case "$action" in
  lock) python_stage "" lock ;;
  reassess|semantic|joint|held)
    python_stage "" "$action" --shard "${SLURM_ARRAY_TASK_ID:-0}" "$@"
    ;;
  decide-*)
    python_stage _evaluate "${action#decide-}"
    ;;
  train-lock) python_stage _train train-lock ;;
  qc)
    python_stage _train qc --shard "${SLURM_ARRAY_TASK_ID:-0}" "$@"
    ;;
  fit-semantic|fit-joint|fit-final)
    python_stage _train "$action" --shard "${SLURM_ARRAY_TASK_ID:-0}" "$@"
    ;;
  tests)
    for pattern in 'test_stage1_landmark*.py' 'test_stage1_model_a_v[23].py'; do
      bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m unittest discover -s tests -p "$pattern" -v
    done
    ;;
  viewer)
    python_stage _review viewer
    node=/apps/nodejs/22.12.0/bin/node
    "$node" workflows/multi_anatomy/pipeline_replay/check.mjs "$out/review/viewer"
    "$node" workflows/multi_anatomy/pipeline_replay/verify_scan.js /apps/chrome/bin/chrome \
      "$root/stage1-pipeline-replay-bmode-20261211/before" "$out/review/viewer" "$out/verification" V26-Selected-S0
    ;;
  heatmap) python_stage _review heatmap ;;
  package)
    python_stage _review package
    ;;
esac

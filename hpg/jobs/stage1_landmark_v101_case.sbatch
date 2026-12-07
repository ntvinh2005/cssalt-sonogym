#!/usr/bin/env bash
#SBATCH --job-name=sg-v101-case
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:l4:1
#SBATCH --mem=18G
#SBATCH --time=00:24:00
set -euo pipefail

project="${1:?SonoGym project root}"
output="${2:?V10.1 output root}"
selection="${3:?Selected case ID or array list file}"
final_stage="${4:-capture}"
[[ "$final_stage" == capture || "$final_stage" == reference ]] || exit 2
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  mapfile -t cases < "$selection"
  case="${cases[$SLURM_ARRAY_TASK_ID]:?Missing selected case in array list}"
else
  case="$selection"
fi
[[ "$case" =~ ^s[0-9]{4,6}$ ]] || { echo "Invalid anatomy ID" >&2; exit 2; }
[[ "${SLURM_JOB_ACCOUNT:-}" == anest-dept && "${SLURM_CPUS_PER_TASK:-0}" -eq 2 ]] || exit 2

runtime="${project}-runtime"
data="$output/cases/$case"
partition="$output/partitions.json"
baseline="$project/artifacts"
actor_a="$baseline/stage1-3d-landmark-detection-20261204"
prior="$baseline/stage1-scaled-bone-surface-20261204"
v51="$baseline/stage1-model-b-v5-1-20261204"
run=(bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m workflows.multi_anatomy.stage1_landmark_v101_acquisition)
"${run[@]}" prepare "$data" "$partition" "$case" "$output/native/$case"

if [[ ! -s "$data/capture.json" ]]; then
  for stage in preflight raster; do
    path="$data/acquisitions/${case}_${stage}"
    if [[ -e "$path" ]]; then
      mv -T -- "$path" "$path.interrupted-$SLURM_JOB_ID"
    fi
  done
  export SONOGYM_ALLOWED_CAPTURE_CPUS=2
  export SONOGYM_PREFLIGHT_TIMEOUT_SECONDS="${SONOGYM_PREFLIGHT_TIMEOUT_SECONDS:-300}"
  [[ "$SONOGYM_PREFLIGHT_TIMEOUT_SECONDS" =~ ^[1-9][0-9]{1,3}$ &&
     "$SONOGYM_PREFLIGHT_TIMEOUT_SECONDS" -ge 30 ]] || exit 2
  bash hpg/jobs/stage1_scaled_capture.sbatch "$project/.sonogym.env" "$data" "$data/packages" \
      "$(( $(date +%s) + SONOGYM_PREFLIGHT_TIMEOUT_SECONDS + 635 ))" "$case"
fi

"${run[@]}" reconstruct "$data" "$partition" "$case" "$actor_a" "$prior" "$v51"

export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
spine="$runtime/external/Spine_Subregions/V1"
export nnUNet_raw_data_base="$spine/nnUNet_raw"
export nnUNet_preprocessed="$spine/nnUNet_preprocessed"
export RESULTS_FOLDER="$spine/nnUNet_results"
trainer=nnUNetTrainerV2__nnUNetPlansv2.1
model="$RESULTS_FOLDER/nnUNet/3d_fullres/Task005/$trainer"
archive="$spine/$trainer.zip"
dst="$data/privileged/ct_semantic"
if [[ ! -s "$dst/$case.nii.gz" ]]; then
  printf '%s  %s\n' \
    cf75b36a5b495866aaf15ccacd6335fff5998d9c2b054638a32832b1f93e5462 "$model/plans.pkl" \
    a36759a0e8965192b2a88e874e5a77ad64a6cf011d148c22a93f6a8ee4aad875 "$model/fold_0/model_final_checkpoint.model" \
    5067e4b13e224cdadb4b0ef17279cd8300270b3e0f6008145888554dc50de748 "$model/fold_0/model_final_checkpoint.model.pkl" | sha256sum -c -
  mkdir -p "$dst" "$data/privileged/ct_batch"
  batch="$(mktemp -d "$data/privileged/ct_batch/$SLURM_JOB_ID.XXXXXX")"
  ln -s "$data/privileged/ct_inputs/${case}_0000.nii.gz" "$batch/${case}_0000.nii.gz"
  /usr/bin/time -v -o "$dst/${case}_resources.txt" \
    "$runtime/envs/nnunet-v1-spine-subregions/bin/nnUNet_predict" \
    -i "$batch" -o "$batch/output" -t 005 -m 3d_fullres -tr nnUNetTrainerV2 \
    -p nnUNetPlansv2.1 -f 0 --num_threads_preprocessing 1 --num_threads_nifti_save 1 -chk model_final_checkpoint
  mv -- "$batch/output/$case.nii.gz" "$dst/$case.nii.gz"
fi
"${run[@]}" spine "$data" "$partition" "$case" "$archive"
if [[ "$final_stage" == reference ]]; then
  bash hpg/jobs/stage1_landmark_v101_reference.sbatch "$runtime" "$output" "$case"
fi

#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:l4:1
#SBATCH --mem=14G
#SBATCH --time=00:20:00
set -euo pipefail
rt="${1:?}"
data="${2:?}"
source="${3:?}"
prior="${4:?}"
v51="${5:?}"
shift 5
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$rt/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/sonogym-v81-$SLURM_JOB_ID"
model="$rt/external/Spine_Subregions/V1"
export nnUNet_raw_data_base="$model/nnUNet_raw"
export nnUNet_preprocessed="$model/nnUNet_preprocessed"
export RESULTS_FOLDER="$model/nnUNet_results"
archive="$model/nnUNetTrainerV2__nnUNetPlansv2.1.zip"
printf '%s  %s\n' 384b6ead3dd4df2b34d3fc6dc1d72c845dab76807b237a488c91d56758c06938 "$archive" | sha256sum -c -
mkdir -p "$data/privileged/ct_semantic"
for case in "$@"; do
  test -s "$data/acquisitions/${case}_raster/public/ultrasound.npz"
  batch="$data/privileged/ct_batch/$case"
  mkdir -p "$batch"
  ln -s "$data/privileged/ct_inputs/${case}_0000.nii.gz" "$batch/${case}_0000.nii.gz"
  /usr/bin/time -v -o "$data/privileged/ct_semantic/${case}_resources.txt" \
    "$rt/envs/nnunet-v1-spine-subregions/bin/nnUNet_predict" \
    -i "$batch" -o "$batch/output" -t 005 -m 3d_fullres -tr nnUNetTrainerV2 \
    -p nnUNetPlansv2.1 -f 0 --num_threads_preprocessing 1 --num_threads_nifti_save 1 -chk model_final_checkpoint
  mv "$batch/output/$case.nii.gz" "$data/privileged/ct_semantic/$case.nii.gz"
  "$rt/envs/sonogym/bin/python" -m workflows.multi_anatomy.stage1_landmark_v81_data reconstruct \
    "$data" "$source" "$prior" "$v51" "$case"
done

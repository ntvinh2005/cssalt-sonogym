#!/usr/bin/env bash
#SBATCH --job-name=sg-lm-ct
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:l4:1
#SBATCH --mem=24G
#SBATCH --time=00:34:00
set -euo pipefail
runtime="${1:?Runtime}"
dataset="${2:?Dataset}"
study="${3:?Campaign}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$runtime/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
export MPLBACKEND=Agg MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/sg-lm-$SLURM_JOB_ID"
model="$runtime/external/Spine_Subregions/V1"
export nnUNet_raw_data_base="$model/nnUNet_raw"
export nnUNet_preprocessed="$model/nnUNet_preprocessed"
export RESULTS_FOLDER="$model/nnUNet_results"
archive="$model/nnUNetTrainerV2__nnUNetPlansv2.1.zip"
printf '%s  %s\n' 384b6ead3dd4df2b34d3fc6dc1d72c845dab76807b237a488c91d56758c06938 "$archive" | sha256sum -c -
"$runtime/envs/sonogym/bin/python" -u -m workflows.multi_anatomy.stage1_landmark_ct crop "$runtime" "$dataset" "$study"
"$runtime/envs/nnunet-v1-spine-subregions/bin/nnUNet_predict" \
    -i "$study/ct_inputs" -o "$study/ct_semantic" -t 005 -m 3d_fullres -tr nnUNetTrainerV2 \
    -p nnUNetPlansv2.1 -f 0 --num_threads_preprocessing 1 --num_threads_nifti_save 1 -chk model_final_checkpoint

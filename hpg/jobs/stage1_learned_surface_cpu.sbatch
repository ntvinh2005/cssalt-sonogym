#!/usr/bin/env bash
#SBATCH --job-name=sg-bone-cpu
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-default
#SBATCH --qos=anest-dept-b
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:12:00

set -euo pipefail
phase="${1:?labels or evaluate}"
source_dir="${2:?Archived raster campaign}"
output_dir="${3:?Learned reconstruction campaign}"
python="${4:?Pinned SonoGym Python executable}"
export PYTHONPATH="$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation:${python%/sonogym/bin/python}/stage1-python"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONNOUSERSITE=1 MPLBACKEND=Agg
case "$phase" in
    labels)
        "$python" -u -m workflows.multi_anatomy.stage1_learned_labels "$source_dir" "$output_dir/data"
        ;;
    evaluate)
        "$python" -u -m workflows.multi_anatomy.stage1_learned_evaluate "$source_dir" "$output_dir"
        "$python" -u -m workflows.multi_anatomy.stage1_learned_review "$source_dir" "$output_dir"
        ;;
    *)
        echo "Unknown phase: $phase" >&2
        exit 2
        ;;
esac

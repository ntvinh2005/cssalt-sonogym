#!/usr/bin/env bash
#SBATCH --job-name=sg-learned-bone
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --qos=anest-dept
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:l4:1
#SBATCH --mem=10G
#SBATCH --time=00:28:00

set -euo pipefail
source_dir="${1:?Archived raster campaign}"
output_dir="${2:?Learned reconstruction campaign}"
python="${3:?Pinned SonoGym Python executable}"

export PYTHONPATH="$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation:${python%/sonogym/bin/python}/stage1-python"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONNOUSERSITE=1 MPLBACKEND=Agg
git rev-parse HEAD > "$output_dir/base_at_launch.txt"
git status --short > "$output_dir/git_status_at_launch.txt"
"$python" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(), flush=True)'
"$python" -m unittest -v tests/test_stage1_learned_surface.py tests/test_stage1_multilane.py \
    2>&1 | tee "$output_dir/regression.txt"
for entry in F1:s0010 F2:s1365 F3:s1082; do
    fold="${entry%:*}"
    case_id="${entry#*:}"
    "$python" -u -m workflows.multi_anatomy.stage1_learned_surface fit \
        "$output_dir/data" "$output_dir/folds/$fold" "$fold"
    "$python" -u -m workflows.multi_anatomy.stage1_learned_surface predict \
        "$source_dir/acquisitions/${case_id}_raster/public" "$output_dir/folds/$fold" "$output_dir/actor/$case_id"
done

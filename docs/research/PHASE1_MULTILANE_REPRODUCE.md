# Reproduce Phase 1 multi-lane reconstruction

Use the approved HiPerGator allocation and the experiment revision based on `f5efe62d97c461dda1dfaf8727f6a1ffbc6a35a5`. Substitute a new artifact directory and future cutoffs for a repeat. The campaign uses the standing medical reference v1.0 and leaves the sealed patient split unchanged.

```bash
project=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
runtime="$project-runtime"
campaign="$project/artifacts/stage1-multilane-partial-reconstruction-20261203"
packages="$project-data/TotalSegmentator/v2.0.1-subset-10047263/sonogym-phase31"
historical="$runtime/assets/data/HumanModels/selected_dataset_stl/s0010"
cfg=experiments/multi_anatomy/stage1_multilane/protocol.json
cd "$campaign/checkout"
export PYTHONPATH="$runtime/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
python="$runtime/envs/sonogym/bin/python"
```

Run the audit with job 54026140's CPU invocation. The protocol hashes the existing posterior setup and fixed sweep schedule. The annotated bone footprint does not drive Home selection or waypoint selection.

```bash
sbatch --cpus-per-task=2 --mem=6G --time=00:10:00 --job-name=sg-raster-audit \
  --output="$campaign/audit-%j.log" hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m workflows.multi_anatomy.stage1_multilane_plan "$packages" "$historical" "$campaign/prepared"
```

After the audit, run the fixed capture with job 54026277's launcher. The recorded capture deadline was 15:39 EST. The launcher checks a measured preflight before each raster and preserves partial sweeps and motion receipts.

```bash
stop=$(date -d '2026-12-03 15:39:00 -0500' +%s)
sbatch --time=00:32:00 --deadline=2026-12-03T15:39:00 \
  --output="$campaign/capture-%j.log" --export=ALL,SONOGYM_CONFIG_FILE="$project/.sonogym.env" \
  hpg/jobs/stage1_multilane_capture.sbatch "$campaign" "$packages" "$stop" s0010 s1365 s1082
```

Run the following blocks as serial CPU jobs on `anest-dept`. Jobs 54034372 and 54034400 ran the actor and evaluator in separate processes. The actor takes the public folder. The evaluator checks its seal before opening the privileged labels.

```bash
for patient in s0010 s1365 s1082; do
  "$python" -m workflows.multi_anatomy.stage1_multilane_actor \
    "$campaign/acquisitions/${patient}_raster/public" "$campaign/clouds/$patient/actor" "$cfg"
done
for patient in s0010 s1365 s1082; do
  "$python" -m workflows.multi_anatomy.stage1_multilane_evaluate "$campaign" "$cfg" "$patient"
done
"$python" -m workflows.multi_anatomy.stage1_multilane_review "$campaign" s0010 s1365 s1082
"$python" -m workflows.multi_anatomy.stage1_multilane_report "$campaign" "$cfg"
```

The original camera observations and action receipts remain in `acquisitions`. The PLY and NPZ exports preserve robot-base millimetres, frame and lane IDs, and echo score. Fused exports store observation, frame, and lane counts. `review/reconstruction.html` embeds the point clouds and uses WebGL. The actual coordinate arrays remain in the PLY/NPZ files. The static PNGs provide a fallback without WebGL. `review/video_receipt.json` records the number of decoded frames in the chronological B-mode playback.

```bash
for file in test_stage1_multilane.py test_stage1_synchronization.py test_stage1_confirmation.py; do
  "$python" -m unittest discover -s tests -p "$file" -v
done
```

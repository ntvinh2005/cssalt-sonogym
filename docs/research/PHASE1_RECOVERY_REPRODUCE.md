# Reproduce the Phase 1 synchronization recovery

The campaign preserves the 50 archived sweeps and creates separate outputs for the replay and fresh acquisition. The input revision is `1177bcd6a38c52f27c00204843522b103162c134`. The medical reference is v1.0 with SHA-256 `fb402b21569c04a0b0ec868a81104d9a87378f9cde9d9b509aebda16a736ea71`. INFO-01, INFO-02, INFO-05, OBS-01, OBS-03 and MET-01–03 apply.

Run from the recovery checkout. The source archive is read-only in this experiment. Replace the output root and cutoff for a repeat. The recorded campaign cutoff was 2026-12-03 13:31:16 EST.

```bash
project=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
previous="$project/artifacts/multi-anatomy-stage1-generalization-20261203"
campaign="$project/artifacts/stage1-synchronization-observability-recovery-20261203"
runtime="$project-runtime"
packages="$project-data/TotalSegmentator/v2.0.1-subset-10047263/sonogym-phase31"
bundle="$runtime/outputs/unity_two_stage_transfer/stage1_group_a_v7/51209243/results/stage1_group_a.joblib"
export PYTHONPATH="$runtime/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
mkdir -p "$campaign"
python="$runtime/envs/sonogym/bin/python"
for file in test_stage1_synchronization.py test_multi_anatomy_stage1.py test_stage1_confirmation.py test_stage1_supervised_pilot.py; do
    "$python" -m unittest discover -s tests -p "$file" -v
done
"$python" -m workflows.multi_anatomy.stage1_recovery_prepare "$previous/prepared" "$campaign/prepared"

archive_job=$(sbatch --parsable --cpus-per-task=2 --time=00:12:00 --mem=6G \
    --deadline=2026-12-03T13:24:00 --job-name=sg-p1-sync-replay --output="$campaign/replay-%j.log" \
    --export=ALL,STAGE1_STOP_EPOCH=1796322240 hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
    -m workflows.multi_anatomy.stage1_recovery --previous "$previous" --prepared "$previous/prepared" \
    --acquired "$previous/acquisitions-v2" --bundle "$bundle" --output "$campaign/replay")

capture_job=$(sbatch --parsable --dependency="afterany:$archive_job" --time=00:07:00 \
    --deadline=2026-12-03T13:24:00 --job-name=sg-p1-sync-capture --output="$campaign/capture-%j.log" \
    --export=ALL,SONOGYM_CONFIG_FILE="$project/.sonogym.env",STAGE1_CAPTURE_SLOTS=0,STAGE1_SYNCHRONIZED_POSE=1 \
    hpg/jobs/multi_anatomy_stage1_capture.sbatch "$campaign" "$packages" 1796322240 s1365 s1082 s1336)

sbatch --parsable --dependency="afterany:$capture_job" --cpus-per-task=2 --time=00:04:00 --mem=5G \
    --deadline=2026-12-03T13:28:00 --job-name=sg-p1-sync-fresh-replay --output="$campaign/fresh-replay-%j.log" \
    --export=ALL,STAGE1_STOP_EPOCH=1796322480 hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
    -m workflows.multi_anatomy.stage1_recovery --previous "$previous" --prepared "$campaign/prepared" \
    --acquired "$campaign/acquisitions" --bundle "$bundle" --output "$campaign/fresh-replay" --fresh
```

After the CPU scoring job finishes, recreate the compact visual review and report.

```bash
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$python" -m workflows.multi_anatomy.stage1_recovery_review "$previous" "$campaign"
"$python" -m workflows.multi_anatomy.stage1_recovery_report "$campaign" "$previous"
```

The archived replay reuses the original actor score arrays after matching frame hashes, candidate order, prediction seals and probability file SHA-256. Fresh scoring loads the same frozen estimators. C2 uses the held-out development checkpoint for each corresponding patient, and the validation checkpoint for the two retrospective validation anatomies. The original frozen checkpoint SHA-256 is `474c02174b7d8cd47ac448e2fab1d50da559514e3fb6aa62c2640f2b7f2933d4`. The multi-anatomy validation checkpoint SHA-256 is `5326aba013bcab16fb7bc504a02822288f2b87d5aca257ebce119a8a48dfe3b6`. The eight fold checksums are sealed in the previous campaign's verification receipt.

Jobs for the recorded run were 54012984 for archival replay, 54014027 for successful simulator execution, and 54014220 for fresh scoring. The initial job 54012727 stopped before acquisition when the launcher rejected the two-CPU request. The working launch uses four CPUs and one L4 after the archived CPU job releases its resources.

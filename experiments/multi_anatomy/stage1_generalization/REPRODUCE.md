# Reproducing the Phase 1 generalization campaign

Run these commands from the experiment checkout on HiPerGator. Start with a fresh output directory.
The task reads public simulator sweeps for the actor and joins protected label slices only after prediction sealing.
Clinical target validation remains NOT_ESTABLISHED.

```bash
project=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
runtime="$project-runtime"
data="$project-data/TotalSegmentator/v2.0.1-subset-10047263"
historical="$runtime/outputs/unity_two_stage_transfer"
out="$project/artifacts/multi-anatomy-stage1-reproduction"
mkdir -p "$out"
start_epoch=$(date +%s)
capture_cutoff=$((start_epoch + 84 * 60))
study_cutoff=$((start_epoch + 111 * 60))
review_cutoff=$((start_epoch + 114 * 60))
baseline=$(sbatch --parsable --job-name=sg-p1-replay --output="$out/baseline-%j.log" \
  hpg/jobs/two_stage_stage1_group_a_replay.sbatch "$runtime" \
  "$historical/stage1_group_a_confirmation/51213110" "$out/baseline")
audit=$(sbatch --parsable --dependency="afterok:$baseline" --job-name=sg-p1-audit \
  --output="$out/audit-%j.log" --time=00:12:00 hpg/jobs/multi_anatomy_stage1_cpu.sbatch \
  "$runtime" -m workflows.multi_anatomy.stage1_prepare "$data" "$out/prepared")

capture=$(sbatch --parsable --dependency="afterok:$audit" --job-name=sg-p1-acquire \
  --output="$out/capture-%j.log" \
  --export=ALL,SONOGYM_CONFIG_FILE="$project/.sonogym.env",STAGE1_ACQUISITIONS_DIR=acquisitions-v2 \
  hpg/jobs/multi_anatomy_stage1_capture.sbatch "$out" "$data/sonogym-phase31" "$capture_cutoff")

study=$(sbatch --parsable --dependency="afterany:$capture" --time=00:35:00 --mem=10G \
  --job-name=sg-p1-analysis --output="$out/study-%j.log" --export=ALL,STAGE1_STOP_EPOCH="$study_cutoff" \
  hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m workflows.multi_anatomy.stage1_study \
  --prepared "$out/prepared" --acquired "$out/acquisitions-v2" \
  --bundle "$historical/stage1_group_a_v7/51209243/results/stage1_group_a.joblib" \
  --historical-fit "$historical/g0_g1_v2/50908807" \
  --historical-confirmation "$historical/stage1_group_a_confirmation/51213110" \
  --output "$out/analysis" --stop-epoch "$study_cutoff")

sbatch --parsable --dependency="afterok:$study" --time=00:06:00 --mem=3G \
  --job-name=sg-p1-review --output="$out/review-%j.log" --export=ALL,STAGE1_STOP_EPOCH="$review_cutoff" \
  hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m workflows.multi_anatomy.stage1_review \
  "$out/analysis" "$out/review"
```

For exact acquisition replay, use the sealed actual receipt and raw archives in the named campaign artifact directory.
Reacquisition will sample a new simulator execution from the same inputs.
The corrected launcher automatically dispatches the prepared short sweep after a failed wide sweep.
In the original run, short follow-ups used a separate serialized job because Isaac returned zero even on some motion failures. The analysis processed the combined original acquisitions.
The two recorded historical s0010 runs supply archived fitting and regression data only. They do not cause any new captures at the reserved historical seeds.

To replay the analysis without simulation, point `--prepared` and `--acquired` to the original locked archive and `--output` to a fresh directory.
The archive contains per-session prediction seals, declared inputs, model and acquisition specifications, and checkpoint manifests.
Read `PHASE1_HANDOFF_CONTRACT.md` for the output coordinate conventions.

Run the offline pose synchronization diagnostic against the original recordings.
The 0.13 m offset is the simulator's tool-to-contact offset in `US_slicer.py` and `GTDiscreteMotionGenerator`.
This command reads evaluator-only snapshots and preserves the sealed actor predictions.

```bash
"$runtime/envs/sonogym/bin/python" -m workflows.multi_anatomy.stage1_pose_audit \
  "$out/acquisitions-v2" "$out/analysis/pose_synchronization_audit.json" --contact-offset-m 0.13
"$runtime/envs/sonogym/bin/python" -m workflows.multi_anatomy.stage1_report "$out"
```

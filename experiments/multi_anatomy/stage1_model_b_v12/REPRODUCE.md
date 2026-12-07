# Reproduce Model B V12

Run from the V12 checkout. Keep two concurrent two-CPU jobs or fewer.
The CPU-only QoS is `anest-dept-b`. GPU jobs use the enrolled
`anest-dept` QoS and request one L4 each.

```bash
project=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
runtime="${project}-runtime"
data="$project/artifacts/stage1-model-b-v10-1-20261207"
previous="$project/artifacts/stage1-model-b-v11-1-20261207"
refinement="$project/artifacts/stage1-model-b-v11-2-20261207"
browser="$project/artifacts/stage1-model-b-v7-20261205/browser_runtime"
out="$project/artifacts/stage1-model-b-v12-reproduction"
mkdir -p "$out"
roles=$(sbatch --parsable --account=anest-dept --qos=anest-dept-b --cpus-per-task=2 --mem=4G --output="$out/roles-%j.log" \
  hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m workflows.multi_anatomy.stage1_landmark_v12_train roles "$data" "$previous" "$refinement" "$out")
train=hpg/jobs/stage1_landmark_v12_train.sbatch
fold=$(sbatch --parsable --time=00:22:00 --mem=2304M --dependency=afterok:"${roles%%;*}" \
  --kill-on-invalid-dep=yes --output="$out/fold-%j.log" "$train" "$runtime" fold-loop "$data" "$previous" "$refinement" "$out")
sbatch --dependency=afterok:"${roles%%;*}" --kill-on-invalid-dep=yes --mem=6G --output="$out/target-%j.log" \
  hpg/jobs/stage1_landmark_v12_target.sbatch "$project" "$data" "$out" pilot
```

Use the same target script with `extension` only when the pilot
needs more independent qualified fitting cases. The executed pilot
used the sealed trajectories and split capture from reference work.
For staged cases, the existing `stage1_landmark_v101_case.sbatch`
can run with `capture` using one L4 and the measured host-memory
budget. Run `stage1_landmark_v101_reference.sbatch --panels` as a
separate CPU step after each success. The five lower-memory cases
used 4,480 MiB and s0812 used 4,608 MiB. Freeze the compact,
prediction-blinded panel review before J-Hard training. Run the calculation
stages below in the displayed order or with successful-dependency
chains within the CPU limit. Target qualification follows completed
acquisitions. `target` graph construction and J-Hard require qualified
targets. If the GPU pilot is resource-blocked, preserve the evidence
and report the natural-only comparison without a J-Hard result.

```bash
prep=hpg/jobs/stage1_landmark_v12_data.sbatch
driver=hpg/jobs/stage1_landmark_v12_cpu.sbatch
for role in core fold graph; do
  sbatch "$prep" "$runtime" "$role" "$data" "$previous" "$refinement" "$out"
  # Wait for capacity and successful completion before the next submission.
done
sbatch --mem=2304M "$train" "$runtime" JC "$data" "$previous" "$refinement" "$out"
sbatch "$prep" "$runtime" qualify "$data" "$previous" "$refinement" "$out"
sbatch "$prep" "$runtime" target "$data" "$previous" "$refinement" "$out"
sbatch --mem=2304M "$train" "$runtime" JH "$data" "$previous" "$refinement" "$out"
sbatch "$driver" "$runtime" heads "$data" "$previous" "$refinement" "$out"
sbatch "$driver" "$runtime" select "$data" "$previous" "$refinement" "$out"
sbatch "$driver" "$runtime" retrospective "$data" "$previous" "$refinement" "$out"
sbatch "$driver" "$runtime" review "$data" "$previous" "$refinement" "$out" "$browser"
```

On a compute node, package and validate the inspected outputs.

```bash
python3 experiments/multi_anatomy/stage1_model_b_v12/package_review.py "$out"
(cd "$out" && sha256sum -c MODEL_B_V12_REVIEW.zip.sha256)
```

After unpacking the ZIP, open `review/index_actor.html` or
`review/index.html`. The case pages have independent measured
payloads. Select an arm and use the graph operation selector.

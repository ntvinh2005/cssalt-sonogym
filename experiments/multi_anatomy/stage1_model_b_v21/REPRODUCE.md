# Reproduce the V21 Model C audit

Run in the V21 worktree on HiPerGator. Use the sealed V15.0, V15.2, V15.4, V17, V19 and V20 archives and an independent writable result directory. Each command takes one CPU core. No neural checkpoint is regenerated.

```bash
repo=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
archive="$repo/artifacts"
runtime="${repo}-runtime"
out="$archive/stage1-model-b-v21"
cpu=hpg/jobs/multi_anatomy_stage1_cpu.sbatch

bash "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v21 "$archive" "$out" bridge
for shard in 0 1; do
  bash "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v21 "$archive" "$out" actor --workers 2 --shard "$shard"
done
bash "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v21_evaluate "$archive" "$out" detector
for shard in 0 1; do
  bash "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v21_evaluate "$archive" "$out" cases --workers 2 --shard "$shard"
done
bash "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v21_evaluate "$archive" "$out" summarize
bash "$cpu" "$runtime" -m unittest discover -s tests -p 'test_stage1_landmark_v[12][678901]*.py' -v
bash "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v21_review "$archive" "$out" viewer
bash hpg/jobs/stage1_model_b_v21_browser.sh "$archive" "$out"
release=/orange/lampotan/shared/vinhnguyen1/sonogym-v21
mkdir -p -m 700 "$release"
bash "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v21_review "$archive" "$out" package --destination "$release"
(cd "$release" && sha256sum -c MODEL_B_V21_MODEL_C_INTEGRATION_REVIEW.zip.sha256)
```

The actor records V20 candidate, pose, graph, detector and bridge seals and emits exact original candidate IDs. The evaluator opens the registered reference arrays only after actor decisions are sealed. The browser loads reference landmarks only in evaluator mode.

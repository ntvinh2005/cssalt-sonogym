# Reproduce the V20 fixed-pool study

Run from the V20 checkout within authorized HiPerGator compute allocations. Each listed CPU step uses one core, and the diagnostic fitting audit uses one L4 with one CPU. Use the sealed artifact roots and a fresh output directory. V20 retains the historical evidence parameters and never fits an assignment selector.

```bash
repo=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
runtime="${repo}-runtime"
archive="$repo/artifacts"
out="$archive/stage1-model-b-v20"
cpu=hpg/jobs/multi_anatomy_stage1_cpu.sbatch

for shard in 0 1 2; do
  bash "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v20 "$archive" "$out" --workers 3 --shard "$shard"
done
bash "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v20_evaluate "$archive" "$out"
for shard in 0 1; do
  bash "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v20 "$archive" "$out" --workers 2 --shard "$shard" --historical
done
bash "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v20_evaluate "$archive" "$out" --historical
bash "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v20_redundancy "$archive" "$out"
bash "$cpu" "$runtime" -m unittest discover -s tests -p 'test_stage1_landmark_v[12][67890]*.py' -v
bash "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v20_review "$archive" "$out" viewer
bash hpg/jobs/stage1_model_b_v20_browser.sh "$archive" "$out"
bash "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v20_review "$archive" "$out" package
(cd "$out" && sha256sum -c MODEL_B_V20_ASSIGNMENT_AWARE_GRAPH_REVIEW.zip.sha256)
```

Run only the redundancy command on the L4. It recovers the original V17 shared representation on each fitting-side inner scene and estimates label-free descriptor predictability. It contributes no evidence weight or threshold to V20.

The D28 evaluator writes `d28_lock.json` with the actor receipt hashes and advancement result before historical execution. The emitter uses the original measured cloud coordinates. Reference correctness is loaded from the sealed V17/V19 evaluator archive after the maps are sealed.

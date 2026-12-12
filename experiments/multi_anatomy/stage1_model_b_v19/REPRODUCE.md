# Reproduce the V19 frozen-pool campaign

Use the repository root at the V19 commit, on UF HiPerGator with the established SonoGym environment and the sealed V18, V17 and A2 archives. Use a fresh output directory to keep independent receipts. Run the CPU wrapper within an allocation. The descriptor steps use an NVIDIA L4 with the original V17 PyTorch precision setting. Each actor shard, GPU replay or evaluation job requests one CPU. Respect the project-wide four-core limit.

```bash
repo=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
runtime="${repo}-runtime"
archives="$repo/artifacts"
out="$archives/stage1-model-b-v19"
cpu=hpg/jobs/multi_anatomy_stage1_cpu.sbatch

for shard in 0 1; do
  bash "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v19 "$archives" "$out" --workers 2 --shard "$shard"
done
bash "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v19_features "$archives" "$out"
bash "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v19_evaluate "$archives" "$out"

for shard in 0 1; do
  bash "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v19 "$archives" "$out" --workers 2 --shard "$shard" --cohort historical
done
bash "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v19_features "$archives" "$out" --historical
bash "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v19_evaluate "$archives" "$out" --historical
bash "$cpu" "$runtime" -m unittest discover -s tests -p 'test_stage1_landmark_v1[6789]*.py' -v
bash "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v19_review "$archives" "$out" viewer
bash hpg/jobs/stage1_model_b_v19_browser.sh "$archives" "$out"
bash "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v19_review "$archives" "$out" package
(cd "$out" && sha256sum -c MODEL_B_V19_ANATOMICAL_FACTOR_GRAPH_REVIEW.zip.sha256)
```

The D28 evaluator writes `d28_lock.json` before the historical commands can load their cases. It seals all D28 actor receipt hashes and the scoring protocol digest. Human-readable and machine-readable outcomes are in `docs/research` and the result bundle. Large per-case artifacts remain on HiPerGator. `SHA256SUMS` in the bundle identifies the contents individually and the external checksum identifies the complete ZIP.

The shell snippets do not include Slurm authorization or any credentials. The exact execution job IDs and statuses are in the report and release log.

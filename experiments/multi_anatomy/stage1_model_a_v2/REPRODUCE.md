# SonoGym Model A V2 end-to-end review

Extract the complete ZIP. Open **review/viewer/index.html** in Chrome or Edge. Select an anatomy and use **Reconstruction** to compare archived Model A, the fitting-selected V2 detector, and the same detector with multi-view fusion. The new reconstructions default to final P2. The measured point color selector includes A1, H2, available H3, R2/G0, raw detections and Sacrum support. Use **Open evaluator data** to see the corresponding reference.

Each reconstruction retains its own point order, labels, cluster memberships and predictions. The raw cloud view draws a stride sample. The full measured arrays are in **clouds/**. For each E arm, **pipeline/** contains sealed actor arrays and decision receipts, and **evaluation/** holds independent physical correspondence and correctness receipts. The evaluation includes Sacrum-inclusive and lumbar-only fixed support. The per-cohort and per-anatomy CSVs summarize both native and fixed-domain performance.

Read **docs/research/PHASE1_MODEL_A_V2_REPORT.md** for results and the decision. All 44 anatomies have development exposure. Clinical validation is NOT_ESTABLISHED.

## Reproduction on HiPerGator

Check out the V2 experiment branch at the released revision. The experiment uses one L4 GPU, with at most four project CPU cores. Run the CPU and GPU jobs in sequence. Use the archived artifacts and the environment recorded by the receipts.

```bash
project=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
runtime="${project}-runtime"
archive="$project/artifacts"
out="$archive/stage1-model-a-v2-reproduction"
mkdir -p "$out"
sbatch --output="$out/data-%j.log" hpg/jobs/stage1_model_a_v2_data.sbatch "$runtime" "$archive" "$out"
# When the data preparation receipt is sealed
sbatch --output="$out/train-%j.log" hpg/jobs/stage1_model_a_v2_train.sbatch "$runtime" "$out"
# After reconstruction inference
sbatch --output="$out/pipeline-%j.log" hpg/jobs/stage1_model_a_v2_pipeline.sbatch "$runtime" "$archive" "$out" actor
# After all downstream shards
sbatch --output="$out/evaluation-%j.log" hpg/jobs/stage1_model_a_v2_pipeline.sbatch "$runtime" "$archive" "$out" evaluate
# After evaluation, in the project CPU environment
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m workflows.multi_anatomy.stage1_model_a_v2_review "$archive" "$out"
```

Compare the SHA-256 hashes in the checkpoint and actor seals. `sha256sum -c SHA256SUMS` verifies the extracted package. The package excludes training-image files. The archived image and pose hashes, supervision manifests, checkpoint weights, fitting curves and source commands are included.

# Model A V3 reproduction

Use the frozen V2 supervision archive and the project repository's CPU and
L4 wrappers. The D28 plan records the original outer partitions, split-local
fit/selection/calibration separation and audited F1–F7 initialization
dependencies. Archive inputs remain read-only.

```bash
project=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
runtime="${project}-runtime"
archive="$project/artifacts"
v2="$archive/stage1-model-a-v2-20261211"
out="$archive/stage1-model-a-v3-reproduction"
mkdir -p "$out/pipeline"
ln -s "$v2/dataset.json" "$v2/dataset.sha256" "$v2/supervision" "$out/"
ln -s "$v2/pipeline/E0" "$out/pipeline/E0"
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m workflows.multi_anatomy.stage1_model_a_v3 plan "$archive" "$out"
sbatch --output="$out/train-0-%j.log" hpg/jobs/stage1_model_a_v3.sbatch "$runtime" "$archive" "$out" fold-0 fold-1
sbatch --output="$out/train-1-%j.log" hpg/jobs/stage1_model_a_v3.sbatch "$runtime" "$archive" "$out" fold-3 fold-2
# After the two outer groups finish successfully
sbatch --output="$out/final-%j.log" hpg/jobs/stage1_model_a_v3_final.sbatch "$runtime" "$archive" "$out"
# After the full-D28 lock and historical inference
sbatch --output="$out/actor-%j.log" hpg/jobs/stage1_model_a_v3_pipeline.sbatch "$runtime" "$archive" "$out" actor
# After all frozen Model B actor shards finish
sbatch --output="$out/evaluation-%j.log" hpg/jobs/stage1_model_a_v3_pipeline.sbatch "$runtime" "$archive" "$out" evaluate
# In a CPU allocation after evaluation
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m workflows.multi_anatomy.stage1_model_a_v3_report "$archive" "$out"
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m workflows.multi_anatomy.stage1_model_a_v3_review viewer "$archive" "$out"
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m workflows.multi_anatomy.stage1_model_a_v3_review package "$archive" "$out"
```

The offline entry point is `review/viewer/index.html` inside the ZIP. The
scanner uses the original 44 archived B-mode sequences and contact-referenced
calibration. Geometry variants change measured points and predictions within
each case. Evaluator references load separately and use the selected
reconstruction's vertex order. E3 is absent where compatible transfer weights
are unavailable, and E4 appears only after the D28 additive screen.

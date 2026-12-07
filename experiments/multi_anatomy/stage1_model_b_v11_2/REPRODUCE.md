# Reproduce Model B V11.2

Run from the experiment checkout with the existing HiPerGator runtime.
The two array tasks each use two CPU cores in the project allocation.

```bash
project=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
runtime="${project}-runtime"
data="$project/artifacts/stage1-model-b-v10-1-20261207"
previous="$project/artifacts/stage1-model-b-v11-1-20261207"
out="$project/artifacts/stage1-model-b-v11-2-reproduction"
browser="$project/artifacts/stage1-model-b-v7-20261205/browser_runtime"
mkdir -p "$out"
work=hpg/jobs/stage1_landmark_v112.sbatch
dev=$(sbatch --parsable --array=0-1%2 --output="$out/develop-%A_%a.log" "$work" "$runtime" "$data" "$previous" "$out" develop)
sel=$(sbatch --parsable --dependency=afterok:"${dev%%;*}" --kill-on-invalid-dep=yes --output="$out/select-%j.log" "$work" "$runtime" "$data" "$previous" "$out" select)
pred=$(sbatch --parsable --array=0-1%2 --dependency=afterok:"${sel%%;*}" --kill-on-invalid-dep=yes --output="$out/predict-%A_%a.log" "$work" "$runtime" "$data" "$previous" "$out" predict)
score=$(sbatch --parsable --array=0-1%2 --dependency=afterok:"${pred%%;*}" --kill-on-invalid-dep=yes --output="$out/score-%A_%a.log" "$work" "$runtime" "$data" "$previous" "$out" score)
sbatch --dependency=afterok:"${score%%;*}" --kill-on-invalid-dep=yes --output="$out/review-%j.log" "$work" "$runtime" "$data" "$previous" "$out" review "$browser"
```

Verify the four archived model files against the immutable V11.1 split
and model manifests. Verify the V11.1 source prediction seals. Their
recorded paths and digests are in `source_audit.json` of the release.
Copy that checked receipt and its companion digest into the output
root before running the packaging tool on a compute node.

```bash
python3 experiments/multi_anatomy/stage1_model_b_v11_2/package_review.py "$out"
(cd "$out" && sha256sum -c MODEL_B_V11_2_REVIEW.zip.sha256)
```

After extracting the archive, open `review/index_actor.html` or
`review/index.html`. Select an anatomy and an arm. For a refined arm,
choose an accepted graph operation to inspect its measured support.
The evaluator adds qualified semantic correction outcomes.

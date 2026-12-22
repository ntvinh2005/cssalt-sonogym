# V43.1 execution ledger

Base c92589e. CPU replay 56290637 completed on 44 archived cases.
Run from the worktree root. Set d=experiments/multi_anatomy/stage1_v43_1 and p=artifacts/stage1-v43-1.
Inspect squeue -u "$USER" and sacct -j JOBID before resuming. Logs are $p/JOBID.log.
CPU replay command: sbatch -J sf431cpu --time=00:10:00 "$d/job.sh" audit
First GPU gate: sbatch --gpus=l4:1 -J sf431check "$d/job.sh" checks
Use a single pilot lane. Never rerun a completed fit.

Neutrality and gradients passed in 56290868. Real 56290882 started with the frozen 7dd1b93 policy.
Tiny 56290978 missed SP despite no conflicting encoder inputs. Preserve fixed sample and continue with cosine decay, conditional auxiliary only on failure.
Commands after GPU checks, one job per lane: sbatch --gpus=l4:1 "$d/job.sh" real 43043 tracked direct
and sbatch --gpus=l4:1 "$d/job.sh" tiny then sbatch --gpus=l4:1 "$d/job.sh" stages.

Job 56291129 passed after one decay repair. All four classes detected with both tasks. Full fitting sweep 39/443.
Inner study: sbatch --gpus=l4:1 "$d/job.sh" simulation
Compare archived selected V43 balanced 160-budget checkpoint to 160 and 640 on the new shared schedule.
Continue the same trajectory with quarter-peak cosine decay only for at least one point joint increase AND rising macro F1 at each budget, up to 3200. Compare all inner sweeps. Select by joint then macro then earliest. Freeze the visited budgets for other arms before opening outer results.

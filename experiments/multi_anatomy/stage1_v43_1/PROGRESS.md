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

Stability 56291418. At 160 SP missing. All four validation classes at 640, 1069/6086 joint vs 705 archived selected. Role-zero extension allowed. Freeze staged rules in lock.json.
Real lane afterok chain: 56290882 then retrospective 56291615 then repeats then analysis real.
Anatomy lane: 56291418 then feedback 56291633 then outer 43043 F K1 pool G then outer 43143 F then outer 43243 F then analysis sim.
Monitor with python3 "$d/monitor.py" JOBIDS. Resume a failed outer job with the original command after the logged cause is corrected. Verified checkpoints and finished arms are reused.

Job 56291784 exited at the first pooling gradient probe. Legacy E froze Wide.
Enable the same CNN learning as F for pooling, no change to other arms. Retain completed F and K1 fold 0.
Resubmit outer 43043 F K1 pool G and redirect only the campaign's blocked dependencies. Preserve the original log.

56290882 completed 9 tracked + 9 direct fits. Retrospective 56291615 and physical rescoring 56291799 completed.
56291783 recorded the signed calibration trigger, no further real fits. 56292900 resumed anatomical comparisons. 56291800 redirected afterok to 56292900. Additional pair 56291829 uses the second lane. Statistics 56291833 depend on both extra pairs. CPU gradient exactness 56292894 follows 56291829.
